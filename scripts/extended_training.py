"""Terminal-owned extended HiGen study. Never writes historical data/checkpoints.

prepare/status are read-only toward archives. train is opt-in. smoke is bounded.
"""
import argparse
import contextlib
import copy
import csv
import hashlib
import importlib.metadata
import json
import logging
import lzma
import math
import os
from pathlib import Path
import pickle
import platform
import random
import signal
import subprocess
import sys
import time
import traceback

# Must precede scientific-library imports. CPU thread count is part of identity.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/higen-matplotlib')
import numpy as np
import torch
import yaml
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/extended-training'
COMPARE = (30, 100, 200, 400, 600, 800, 1000)
CONDITIONS = {
    'ws0': {'cache': 'data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b',
            'seeds': (1101, 2202, 3303), 'sample': (501101, 502202, 503303),
            'config': 'configs/ws_multiseed/higen_ws_p000_seed{}.yaml',
            'historical': 'exp/ws_multiseed/ws120_n30_k4_p000/-seed{}'},
    'imdb-a': {'cache': 'data/imdb/cache/imdb_binary120/156e72e4b6362d89',
               'seeds': (51101, 52202, 53303), 'sample': (551101, 552202, 553303),
               'config': 'configs/imdb_binary/higen_imdb_seed{}.yaml',
               'historical': 'exp/imdb_binary/imdb_binary120/-seed{}'},
    'imdb-b': {'cache': 'data/imdb/cache/imdb_binary120/ef7be498dd55f128',
               'seeds': (51101, 52202, 53303), 'sample': (551101, 552202, 553303),
               'config': 'configs/imdb_hierarchy_sensitivity/higen_imdb_sc0_7001_seed{}.yaml',
               'historical': 'exp/imdb_hierarchy_sensitivity/sc0_7001/imdb_binary120/-seed{}'},
}
CORE = ['scripts/extended_training.py', 'model_higen.py', 'utils/higen_data.py',
        'utils/graph_helper.py', 'utils/arg_helper.py', 'utils/gnn_model.py',
        'utils/structural_metrics.py']
CORE = sorted(set(CORE + [str(p.relative_to(ROOT)) for p in (ROOT/'utils').rglob('*.py')]))



STOP_POLICY = {'min_epoch':300, 'patience_epochs':150, 'relative_delta':0.001}


class ValidationStopper:
    """Best raw loss is updated on every decrease; patience only on >=0.1% decrease.

    Compare each observation with the *previous raw best*, not the previous check.
    Subthreshold record decreases save best weights but do not reset patience.
    """
    def __init__(self, policy=None, state=None):
        self.policy = dict(policy or STOP_POLICY)
        self.state = copy.deepcopy(state) if state is not None else {
            'best_loss':None, 'best_epoch':None, 'last_meaningful_epoch':None,
            'last_validation_epoch':None, 'checks':0}

    def observe(self, epoch, loss):
        if not math.isfinite(loss):raise FloatingPointError(f'NaN/Inf validation loss at epoch {epoch}')
        if self.state['last_validation_epoch'] is not None and epoch<=self.state['last_validation_epoch']:
            raise ValueError('Validation epochs must advance; refusing to reset/repeat patience')
        best=self.state['best_loss']; raw_best=best is None or loss<best
        meaningful=best is None or (loss<best and best-loss >= self.policy['relative_delta']*abs(best)-1e-12*max(abs(best),1e-30))
        if raw_best:self.state.update(best_loss=loss,best_epoch=epoch)
        if meaningful:self.state['last_meaningful_epoch']=epoch
        self.state['last_validation_epoch']=epoch;self.state['checks']+=1
        stale=epoch-self.state['last_meaningful_epoch']
        stop=epoch>=self.policy['min_epoch'] and stale>=self.policy['patience_epochs']
        return {'new_best':raw_best,'meaningful_improvement':meaningful,'stale_epochs':stale,'stop':stop}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def trusted_load(path):
    # Only trusted local checkpoints; RNG state includes Python/NumPy objects.
    return torch.load(path, map_location='cpu', weights_only=False)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def rng_state(dataset=None):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'dataset_numpy': dataset.np_rand.get_state() if dataset else None}


def restore_rng(state, dataset=None):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if dataset is not None: dataset.np_rand.set_state(state['dataset_numpy'])


def environment():
    names = ('torch', 'torch-geometric', 'torch-scatter', 'numpy', 'scipy',
             'networkx', 'scikit-learn')
    return {'python': sys.version, 'platform': platform.platform(),
            'packages': {n: importlib.metadata.version(n) for n in names},
            'torch_threads': torch.get_num_threads(),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS')}


def inputs(condition, check_graphs=False):
    """Pin archived serialization files. Do NOT call a dataset loader/preparer."""
    from utils.structural_metrics import validate_hierarchy
    spec = CONDITIONS[condition]; cache = ROOT / spec['cache']
    if not (cache / 'manifest.json').is_file():
        raise RuntimeError(f'Missing archived cache {cache}; stop and report, never rebuild')
    manifest = json.loads((cache / 'manifest.json').read_text())
    assert {k: len(v) for k, v in manifest['splits'].items()} == {'train': 84, 'dev': 12, 'test': 24}
    assert sorted(sum(manifest['splits'].values(), [])) == list(range(120))
    name = manifest['identity']['name']; paths = {}; hashes = {}
    for split, indices in manifest['splits'].items():
        paths[split] = []
        folder = cache / name / f'model_higen_{split}_BFSDC_precompute'
        for rank, index in enumerate(indices):
            path = folder / f'{split}_{rank}.p'
            hgpath = cache / f'hierarchy_{index:04d}_BFSDC.pickle'
            if not path.is_file() or not hgpath.is_file():
                raise RuntimeError(f'Missing archived item {path} or {hgpath}; no automatic reconstruction')
            paths[split].append(str(path)); hashes[str(path.relative_to(ROOT))] = digest(path)
            hashes[str(hgpath.relative_to(ROOT))] = digest(hgpath)
            if check_graphs:
                with path.open('rb') as stream: orders = pickle.load(stream)
                with hgpath.open('rb') as stream: cached = pickle.load(stream)
                assert len(orders) == 1 and orders[0].hg_name == cached.hg_name
                hg = orders[0]
                expected = (f'{name}_source{manifest["source_ids"][index]:04d}'
                            if condition.startswith('imdb') else f'{name}_{index:04d}')
                assert hg.hg_name == expected
                validate_hierarchy(hg.to_networkx(level='all', add_child_cluster=True))
    hashes[str((cache / 'manifest.json').relative_to(ROOT))] = digest(cache / 'manifest.json')
    hashes[str((cache / 'raw_graphs.pickle').relative_to(ROOT))] = digest(cache / 'raw_graphs.pickle')
    identity = {'condition': condition, 'cache': spec['cache'], 'cache_id': manifest['cache_id'],
                'source_ids': manifest.get('source_ids', list(range(120))),
                'splits': manifest['splits'], 'files': hashes}
    return manifest, paths, identity


def configuration(condition, seed, output):
    from utils.arg_helper import update_config_with_defaults
    from utils.graph_helper import PMF_stat_HG
    from utils.higen_data import HigenData
    spec = CONDITIONS[condition]
    if seed not in spec['seeds']: raise ValueError(f'Unsupported seed for {condition}: {seed}')
    original = yaml.safe_load((ROOT / spec['config'].format(seed)).read_text())
    manifest, files, cache_identity = inputs(condition)
    train_graphs = []
    for path in files['train']:
        with open(path, 'rb') as stream: train_graphs.append(pickle.load(stream))
    c = EasyDict(copy.deepcopy(original)); update_config_with_defaults(c)
    c.device = 'cpu'; c.use_gpu = False; c.use_amp = False; c.verbose = 0; c._verbose = 0
    c.logger = logging.getLogger('extended.model'); c.logger.setLevel(logging.WARNING)
    c.save_dir = str(output); c.dataset.data_path = str(ROOT / spec['cache'])
    c.dataset.max_num_nodes_all = (55 if condition.startswith('imdb') else 30)
    c.model.num_levels = c.dataset.num_levels; c.model.temperature = 1
    c.train.max_epoch = 1000; c.train.is_resume = False
    pmf = PMF_stat_HG(train_graphs)
    c.model.max_num_nodes = pmf.max_num_nodes; c.model.stat_HG_pmf = pmf
    # Exactly the same train-only computation used in the original runner.
    c.dataset.sparse_ratio = []
    for level in range(c.dataset.num_levels):
        total_edges = sum(orders[0][level].num_edges for orders in train_graphs)
        total_possible = sum(orders[0][level].num_nodes**2 for orders in train_graphs)
        c.dataset.sparse_ratio.append((total_possible-total_edges)/total_edges)
    train = HigenData(c, files['train'], 84, tag='train')
    dev = HigenData(c, files['dev'], 12, tag='dev')
    # Paths may be absolute here but are never opened in write mode by HigenData.
    assert c.train.batch_size == 2 and c.train.num_workers == 0
    assert c.train.optimizer == 'Adam' and c.train.lr == .0005 and c.train.wd == 0
    assert c.train.lr_decay_epoch == [1000000000]
    identity = {'schema': 1, 'original_configuration': original,
                'cache_fingerprint': canonical_hash(cache_identity),
                'code': {p: digest(ROOT / p) for p in CORE},
                'environment': environment(), 'max_epochs': 1000,
                'validation': 'deterministic sampled model loss every50; validation-only conservative early stop',
                'early_stopping':STOP_POLICY,
                'validation_seed': 9000000 + seed, 'checkpoints': list(COMPARE)}
    return c, original, train, dev, train_graphs, pmf, identity, cache_identity


def model_and_optimizer(c):
    from model_higen import Graph_Gen_MultiLevels
    model = Graph_Gen_MultiLevels(c).to('cpu')
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                 lr=c.train.lr, weight_decay=c.train.wd)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                  milestones=c.train.lr_decay_epoch, gamma=c.train.lr_decay)
    return model, optimizer, scheduler


def loader(dataset, shuffle=True):
    return torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=shuffle,
            num_workers=0, collate_fn=dataset.collate_fn, pin_memory=False, drop_last=False)


def parameter_hash(model):
    h = hashlib.sha256()
    for name, value in model.named_parameters():
        if not isinstance(value, torch.nn.parameter.UninitializedParameter):
            h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def validation(model, dataset, seed):
    """Fixed sampled validation objective, never a fake train-loss substitute."""
    saved_rng = rng_state(); local_rng = dataset.np_rand.get_state()
    modes = {name: module.training for name, module in model.named_modules()}
    # Back up state because forward may update BN buffers or materialize lazy paths.
    state = copy.deepcopy(model.state_dict())
    try:
        seed_all(seed); dataset.np_rand = np.random.RandomState(seed); model.eval()
        values = []
        with torch.no_grad():
            for batch in loader(dataset, shuffle=False):
                value = model(dataset.to_device(batch, 'cpu'))
                if not torch.isfinite(value): raise FloatingPointError('Nonfinite validation loss')
                values.append(float(value))
        # Validation is not allowed to initialize previously unused lazy branches.
        current = model.state_dict()
        for k, value in state.items():
            if isinstance(value, torch.nn.parameter.UninitializedParameter):
                if not isinstance(current[k], torch.nn.parameter.UninitializedParameter):
                    raise RuntimeError(f'Validation materialized previously unused parameter {k}')
        return float(np.mean(values)), len(values)
    finally:
        model.load_state_dict(state)
        for name, module in model.named_modules(): module.training = modes[name]
        restore_rng(saved_rng); dataset.np_rand.set_state(local_rng)


class Tee:
    def __init__(self, terminal, stream): self.terminal, self.stream = terminal, stream
    def write(self, text):
        self.terminal.write(text); self.stream.write(text); self.flush()
    def flush(self): self.terminal.flush(); self.stream.flush()
    def isatty(self): return False


@contextlib.contextmanager
def run_lock(directory):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as f:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError(f'Another process owns {directory}')
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)


def fmt(seconds):
    seconds = max(0, int(seconds)); return f'{seconds//3600:02}:{seconds%3600//60:02}:{seconds%60:02}'


def train_run(condition, seed, *, resume=False, output=None, stop_epoch=1000,
              validation_interval=50, max_batches=None, interrupt_batch=None, signal_batch=None, early_policy=None):
    """stop_epoch/max_batches are private smoke controls, not public study options."""
    output = Path(output or OUT / condition / f'seed{seed}')
    with run_lock(output), (output / 'training.log').open('a', buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            with (output / 'invocations.jsonl').open('a') as stream:
                stream.write(json.dumps({'argv':sys.argv,'condition':condition,'seed':seed,'resume':resume,
                    'stop_epoch':stop_epoch,'max_batches_smoke_only':max_batches,'started':time.strftime('%Y-%m-%dT%H:%M:%S%z')})+'\n')
            c, original, train, dev, _, _, identity, cache_identity = configuration(condition, seed, output)
            policy=dict(early_policy or STOP_POLICY)
            if early_policy is not None:identity['early_stopping']=policy
            fingerprint = canonical_hash(identity)
            existing = output / 'checkpoints/latest.pt'
            if not resume and existing.exists(): raise RuntimeError('Existing run; use --resume, never overwrite')
            if resume and not existing.exists(): raise RuntimeError('No complete-epoch checkpoint to resume')
            if (output / 'identity.json').exists():
                if json.loads((output / 'identity.json').read_text()) != identity:
                    raise RuntimeError('Config/cache/code/environment identity changed; refusing unsafe continuation')
            else:
                atomic_json(output / 'identity.json', identity)
                atomic_json(output / 'source-cache.json', cache_identity)
                atomic_json(output / 'training-statistics.json',{'fit_source_ids':[cache_identity['source_ids'][i] for i in cache_identity['splits']['train']],
                    'max_num_nodes':list(map(int,c.model.stat_HG_pmf.max_num_nodes)),
                    'max_num_nodes_part':list(map(int,c.model.stat_HG_pmf.max_num_nodes_part)),
                    'root_statistics':[list(map(int,row)) for row in c.model.stat_HG_pmf.graph_stat_list]})
                atomic_json(output / 'environment.json', environment())
                effective = copy.deepcopy(original); effective['train']['max_epoch'] = 1000
                effective['dataset']['max_num_nodes_all'] = c.dataset.max_num_nodes_all
                effective['extended'] = {'cache': CONDITIONS[condition]['cache'], 'seed': seed,
                    'early_stopping': policy, 'resume_boundary': 'complete epoch',
                    'validation_interval': validation_interval, 'validation_seed': 9000000+seed,
                    'generation_separate_process': True, 'checkpoint_identity': fingerprint}
                (output / 'config.yaml').write_text(yaml.safe_dump(effective, sort_keys=False))
                resolved=copy.deepcopy(dict(c));resolved.pop('logger',None)
                resolved['model']=dict(resolved['model']);resolved['model'].pop('stat_HG_pmf',None)
                def primitive(value):
                    if isinstance(value,dict):return {k:primitive(v) for k,v in value.items()}
                    if isinstance(value,(tuple,list)):return [primitive(v) for v in value]
                    if isinstance(value,np.generic):return value.item()
                    return value
                (output / 'resolved-config.yaml').write_text(yaml.safe_dump(primitive(resolved),sort_keys=False))
            seed_all(seed)
            model, optimizer, scheduler = model_and_optimizer(c)
            train_loader = loader(train); assert len(train_loader) == 42
            history = []; epoch = step = 0; elapsed_before = 0.
            init_hash = parameter_hash(model)
            stopper=ValidationStopper(policy)
            termination=None
            if resume:
                state = trusted_load(existing)
                if state['identity_sha256'] != fingerprint: raise RuntimeError('Checkpoint identity mismatch')
                model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
                scheduler.load_state_dict(state['scheduler']); history = state['history']
                epoch = state['epoch']; step = state['optimizer_step']; elapsed_before = state['elapsed_seconds']
                init_hash = state['initial_materialized_parameter_sha256']
                if state.get('early_stopping_policy')!=policy or 'early_stopping_state' not in state:
                    raise RuntimeError('Checkpoint lacks matching early-stopping state; no implicit patience reset/migration')
                stopper=ValidationStopper(policy,state['early_stopping_state'])
                termination=state.get('termination')
                if termination is not None:
                    print(f'ALREADY FINISHED at epoch {epoch}: {termination}; resume will not restart patience')
                    return 'already_finished'
                restore_rng(state['rng'], train)
                print(f'RESUME [{condition} | seed={seed}] completed epoch {epoch}, step {step}, LR {optimizer.param_groups[0]["lr"]}')
            started = time.perf_counter(); requested = [False]
            def stop_signal(signum, frame):
                requested[0] = True
                print('INTERRUPTION REQUESTED: finishing current epoch; checkpoint will be atomic. A second signal still waits safely.')
            previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
            for sig in previous: signal.signal(sig, stop_signal)
            def checkpoint(completed, designated=False, new_best=False, final_reason=None):
                state = {'format': 'higen-extended-v2', 'model': model.state_dict(),
                         'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                         'epoch': completed, 'optimizer_step': step,
                         'rng': rng_state(train), 'history': history,
                         'elapsed_seconds': elapsed_before+time.perf_counter()-started,
                         'identity_sha256': fingerprint, 'cache_sha256': identity['cache_fingerprint'],
                         'initial_materialized_parameter_sha256': init_hash,
                         'configuration': original, 'complete_epoch_boundary': True,
                         'early_stopping_policy':policy,'early_stopping_state':copy.deepcopy(stopper.state),
                         'termination':final_reason}
                if designated:
                    path = output / f'checkpoints/epoch_{completed:04d}.pt'
                    atomic_torch(path, state)
                    print(f'CHECKPOINT saved {path}')
                if new_best:
                    atomic_torch(output/'checkpoints/best-validation.pt',state)
                    print(f'BEST VALIDATION checkpoint epoch {completed}: {stopper.state["best_loss"]:.6f}')
                if final_reason is not None:
                    atomic_torch(output/'checkpoints/final.pt',state)
                    atomic_json(output/'completion.json',{'epoch':completed,'optimizer_step':step,
                        'reason':final_reason,'best_validation_epoch':stopper.state['best_epoch'],
                        'best_validation_loss':stopper.state['best_loss'],
                        'last_meaningful_epoch':stopper.state['last_meaningful_epoch']})
                atomic_torch(existing, state)
                atomic_json(output / 'history.json', history)
                with (output / 'history.csv.tmp').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(history[0]) if history else
                        ['epoch','optimizer_step','train_loss','validation_loss','learning_rate','epoch_seconds','elapsed_seconds','eta_seconds'])
                    writer.writeheader(); writer.writerows(history)
                os.replace(output / 'history.csv.tmp', output / 'history.csv')
            try:
                if not resume: checkpoint(0)
                for current in range(epoch+1, stop_epoch+1):
                    t0=time.perf_counter(); model.train(); losses=[]
                    # Match the historical bounded next(iterator) loop exactly.
                    # Exhausting RandomSampler via a Python for-loop can consume an extra
                    # randperm at StopIteration and alter the next epoch's Torch RNG.
                    train_iterator=iter(train_loader)
                    for batch_index in range(1,len(train_loader)+1):
                        batch=next(train_iterator)
                        optimizer.zero_grad()
                        value = model(train.to_device(batch, 'cpu'))
                        if not torch.isfinite(value):
                            raise FloatingPointError(f'NaN/Inf train loss at epoch {current}, batch {batch_index}')
                        value.backward()
                        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                            raise FloatingPointError(f'NaN/Inf gradient at epoch {current}, batch {batch_index}')
                        optimizer.step(); step += 1; losses.append(float(value.detach()))
                        if signal_batch == (current,batch_index): os.kill(os.getpid(),signal.SIGINT)
                        if interrupt_batch == (current,batch_index):
                            raise RuntimeError('SMOKE simulated abrupt mid-epoch process failure')
                        if max_batches and batch_index >= max_batches: break
                    scheduler.step(); val = None;decision=None
                    if validation_interval and current % validation_interval == 0:
                        print(f'VALIDATION [{condition} | seed={seed}] epoch {current}: fixed held-out-dev samples; validation-only stopping, no test selection')
                        val, count = validation(model, dev, 9000000+seed)
                        assert count == 6
                        decision=stopper.observe(current,val)
                        print(f'VALIDATION STATE best={stopper.state["best_loss"]:.6f} at {stopper.state["best_epoch"]}; '
                              f'meaningful={decision["meaningful_improvement"]}; stale={decision["stale_epochs"]}/{policy["patience_epochs"]} epochs')
                    elapsed = elapsed_before+time.perf_counter()-started
                    mean_loss=float(np.mean(losses))
                    previous_train=[r['train_loss'] for r in history[-49:]]
                    trend=mean_loss-previous_train[0] if previous_train else None
                    record = {'epoch':current, 'optimizer_step':step,
                        'train_loss':mean_loss, 'validation_loss':val,
                        'train_loss_change_last_50':trend,
                        'best_validation_loss':stopper.state['best_loss'],
                        'best_validation_epoch':stopper.state['best_epoch'],
                        'last_meaningful_epoch':stopper.state['last_meaningful_epoch'],
                        'learning_rate':optimizer.param_groups[0]['lr'],
                        'epoch_seconds':time.perf_counter()-t0, 'elapsed_seconds':elapsed,
                        'eta_seconds':elapsed/current*(1000-current)}
                    history.append(record)
                    reason=(f'validation_stagnation_{policy["patience_epochs"]}_epochs' if decision and decision['stop'] else
                            'maximum_1000_epochs' if current==1000 else None)
                    checkpoint(current, current%50==0 or current in COMPARE or current==stop_epoch,
                               new_best=bool(decision and decision['new_best']),final_reason=reason)
                    print(f'[{condition} | seed={seed}] Epoch {current}/1000 | Step {step}/42000 | '
                          f'Train {record["train_loss"]:.6f} | Val {val if val is not None else "—"} | '
                          f'LR {record["learning_rate"]:.7f} | Epoch {record["epoch_seconds"]:.2f}s | '
                          f'Elapsed {fmt(elapsed)} | ETA-to-cap {fmt(record["eta_seconds"])} | Train trend {trend}', flush=True)
                    if reason:
                        print(f'FINISHED [{condition} | seed={seed}] epoch {current}: {reason}')
                        return 'early_stopped' if decision and decision['stop'] else 'complete'
                    if requested[0]:
                        print('STOPPED SAFELY at complete epoch; resume from checkpoints/latest.pt')
                        return 'interrupted'
                print(f'FINISHED [{condition} | seed={seed}] epoch {stop_epoch}; {step} optimizer steps')
                return 'complete'
            except BaseException as error:
                # Do not serialize a partially applied optimizer step as a complete epoch.
                with (output / 'failures.log').open('a') as f:
                    f.write(time.strftime('%Y-%m-%dT%H:%M:%S')+' '+traceback.format_exc()+'\n')
                print(f'FAILURE: {error}. Latest complete-epoch checkpoint remains intact; partial epoch must be replayed.')
                raise
            finally:
                for sig, handler in previous.items(): signal.signal(sig, handler)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'status':'prepared; full runs NOT launched by preparation',
                'protocol': {'epochs':1000, 'early_stopping':STOP_POLICY, 'updates_per_epoch':42,
                    'updates_per_model':42000, 'updates_are_maximum_not_guaranteed':True, 'start':'fresh historical seeds; old RNG state absent',
                    'comparison_epochs':list(COMPARE),'periodic_checkpoint_interval':50,
                    'validation_interval':50,'generation_count':60}, 'conditions':{}, 'runs':[]}
    fingerprints = {}
    for condition, spec in CONDITIONS.items():
        data, paths, cache = inputs(condition, check_graphs=True)
        fingerprints.update(cache['files'])
        source_config = yaml.safe_load((ROOT/spec['config'].format(spec['seeds'][0])).read_text())
        assert data['identity']['coarsening_seed'] == (7001 if condition=='imdb-b' else 2718)
        manifest['conditions'][condition] = {'cache':spec['cache'], 'cache_id':data['cache_id'],
            'cache_sha256':canonical_hash(cache), 'source_ids':cache['source_ids'], 'splits':data['splits'],
            'coarsening_offset':data['identity']['coarsening_seed'],
            'serialized_validation_files':paths['dev'], 'model':source_config['model'],
            'optimizer':source_config['train'], 'validation_used_for_selection':True}
        for seed, sample in zip(spec['seeds'],spec['sample']):
            config_path=ROOT/spec['config'].format(seed)
            fingerprints[str(config_path.relative_to(ROOT))]=digest(config_path)
            historical=ROOT/spec['historical'].format(seed)
            path=historical/'model_snapshot_0000030.pth'
            old=trusted_load(path)
            fingerprints[str(path.relative_to(ROOT))]=digest(path)
            stats=historical/'train_stats.p';fingerprints[str(stats.relative_to(ROOT))]=digest(stats)
            old_stats=pickle.load(stats.open('rb'));assert old_stats['optimizer_steps']==1260
            generated=historical/'-generation60/gen_graphs_epoch_0000030.pickle.xz'
            fingerprints[str(generated.relative_to(ROOT))]=digest(generated)
            assert set(old)=={'model','optimizer','scheduler','step'} and old['step']==30
            assert old['optimizer']['param_groups'][0]['lr']==.0005
            assert list(old['scheduler']['milestones'])==[1000000000]
            original = yaml.safe_load(config_path.read_text())
            assert original['model']==source_config['model'] and original['train']==source_config['train']
            assert original['seed']==seed and original['test']['sampling_seed']==sample
            plan=copy.deepcopy(original);plan['train']['max_epoch']=1000
            plan['extended']={'pinned_cache':spec['cache'],'early_stopping':STOP_POLICY,
                 'comparison_epochs':list(COMPARE),'validation_every':50,'periodic_checkpoint_every':50}
            config_dest=OUT/'configs'/f'{condition}-seed{seed}.yaml';config_dest.parent.mkdir(exist_ok=True)
            config_dest.write_text(yaml.safe_dump(plan,sort_keys=False))
            planned={'condition':condition,'training_seed':seed,'sampling_seed':sample,
                'source_config':str(config_path.relative_to(ROOT)),
                'planned_config':str(config_dest.relative_to(ROOT)),
                'run_directory':str((OUT/condition/f'seed{seed}').relative_to(ROOT)),
                'historical_checkpoint':str(path.relative_to(ROOT)),
                'historical_checkpoint_bytes':path.stat().st_size,
                'historical_keys':list(old),'historical_exact_resume_supported':False}
            _,_,_,_,_,_,run_identity,_=configuration(condition,seed,OUT/condition/f'seed{seed}')
            c,_,_,_,_,_,_,_=configuration(condition,seed,OUT/condition/f'seed{seed}')
            seed_all(seed);fresh,_,_=model_and_optimizer(c)
            planned['initial_materialized_parameter_sha256']=parameter_hash(fresh)
            assert planned['initial_materialized_parameter_sha256']==old_stats['initial_materialized_parameter_sha256']
            planned['identity_sha256']=canonical_hash(run_identity)
            planned['initial_hash_matches_historical']=True
            manifest['runs'].append(planned)
    a=manifest['conditions']['imdb-a'];b=manifest['conditions']['imdb-b']
    assert a['source_ids']==b['source_ids'] and a['splits']==b['splits']
    atomic_json(OUT/'experiment-manifest.json',manifest)
    atomic_json(OUT/'historical-fingerprints.json',fingerprints)
    atomic_json(OUT/'environment.json',environment())
    (OUT/'packages.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()))+'\n')
    free=__import__('shutil').disk_usage(OUT).free
    atomic_json(OUT/'storage-estimate.json',{'free_bytes_at_prepare':free,
        'old_checkpoint_mean_bytes':float(np.mean([x['historical_checkpoint_bytes'] for x in manifest['runs']])),
        'retained_designated_checkpoints_per_run':21,
        'planned_runs':9,'checkpoint_estimate_bytes':int(9*24*5_000_000),
        'recommended_free_space_bytes':3_000_000_000,
        'note':'Conservative ~1.1 GB checkpoint estimate; allow 3GB including generation/logs. Never auto-delete checkpoints.'})
    print('PREPARED nine run identities. Validated all pinned HGs; no training or coarsening performed.')


def check_historical():
    hashes=json.loads((OUT/'historical-fingerprints.json').read_text())
    changed=[p for p,h in hashes.items() if digest(ROOT/p)!=h]
    if changed: raise RuntimeError(f'Historical artifacts changed: {changed[:5]}')
    print(f'Historical preservation: {len(hashes)} files unchanged')


def discover_checkpoints(directory, epochs=None, all_checkpoints=False):
    directory=Path(directory); available={}; roles={}
    for path in sorted((directory/'checkpoints').glob('epoch_*.pt')):
        epoch=int(path.stem.split('_')[1]);available[epoch]=path;roles.setdefault(epoch,[]).append('periodic_or_designated')
    for alias in ('best-validation','final'):
        path=directory/'checkpoints'/f'{alias}.pt'
        if path.exists():
            state=trusted_load(path);epoch=int(state['epoch'])
            available.setdefault(epoch,path);roles.setdefault(epoch,[]).append(alias)
    wanted=set(epochs) if epochs is not None else (set(available) if all_checkpoints else
        set(COMPARE)|{e for e,rs in roles.items() if any(r in rs for r in ('best-validation','final'))})
    missing=sorted(wanted-set(available))
    selected={e:available[e] for e in sorted(wanted & set(available))}
    if missing:print(f'Unavailable checkpoints skipped: {missing}')
    return selected,roles,missing


def evaluate(condition, seed, epochs=None, *, output=None, count=60, smoke=False, all_checkpoints=False):
    from utils.graph_helper import HG
    from utils.structural_metrics import compare_graph_sets, binary_projection, validate_hierarchy
    import networkx as nx
    directory=Path(output or OUT/condition/f'seed{seed}')
    selected,roles,missing=discover_checkpoints(directory,epochs,all_checkpoints)
    if not selected:raise RuntimeError('No requested checkpoints exist; no generation launched')
    atomic_json(directory/'evaluation-discovery.json',{'selected_epochs':list(selected),'missing_requested':missing,'roles':roles})
    for epoch,path in selected.items():
        c, _, _, _, train_graphs, pmf, identity, _=configuration(condition,seed,directory)
        if not path.exists(): raise RuntimeError(f'Missing checkpoint {path}')
        state=trusted_load(path)
        if state['identity_sha256']!=canonical_hash(identity):raise RuntimeError('Evaluation identity mismatch')
        dest=directory/f'evaluation/epoch_{epoch:04d}'
        if dest.exists():
            if (dest/'metrics.json').exists():
                previous=json.loads((dest/'metrics.json').read_text())
                if previous['checkpoint_sha256']!=digest(path):raise RuntimeError('Existing evaluation is from different checkpoint bytes')
                print(f'Already evaluated epoch {epoch}; retained unchanged');continue
            raise RuntimeError(f'Incomplete evaluation exists: {dest}; inspect failure log, never overwrite silently')
        dest.mkdir(parents=True)
        pmf.compute_stat_of_degree(train_graphs)
        model,_,_=model_and_optimizer(c);model.load_state_dict(state['model']);model.eval()
        sampling_seed=CONDITIONS[condition]['sample'][CONDITIONS[condition]['seeds'].index(seed)]
        seed_all(sampling_seed)
        roots=pmf.sample2(n_sample=count,leaf_edge_weight=1)
        graphs=[];rng=[]
        started=time.perf_counter()
        try:
            for i,(levels,nodes,mass,edges) in enumerate(roots):
                root=HG.make_root_graph(n_levels=levels,num_leafnodes=nodes,
                    sum_leafedges=mass,num_leafedges=edges,hg_name=f'HG{i}').to('cpu')
                before=digest_bytes(torch.get_rng_state().numpy().tobytes())
                with torch.no_grad():hg=model.generate([root])[0]
                graphs.append(hg.to_networkx(level='all',add_child_cluster=True,add_node_parts=False))
                rng.append({'sample':i,'torch_before':before,
                    'torch_after':digest_bytes(torch.get_rng_state().numpy().tobytes())})
            with lzma.open(dest/'generated.pickle.xz','wb') as f:pickle.dump(graphs,f)
            cache=ROOT/CONDITIONS[condition]['cache'];manifest=json.loads((cache/'manifest.json').read_text())
            with (cache/'raw_graphs.pickle').open('rb') as f:raw=pickle.load(f)
            reference=[raw[i] for i in manifest['splits']['test']]
            leaves=[g[-1] for g in graphs];metrics=compare_graph_sets(reference,leaves)
            validity=[]
            for i,g in enumerate(graphs):
                try:validate_hierarchy(g);validity.append({'sample':i,'valid':True})
                except ValueError as error:validity.append({'sample':i,'valid':False,'error':str(error)})
            projected=[binary_projection(g) for g in leaves]
            extra={'density':float(np.mean([nx.density(g) for g in projected])),
                'triangles':float(np.mean([sum(nx.triangles(g).values())/3 for g in projected])),
                'transitivity':float(np.mean([nx.transitivity(g) for g in projected])),
                'per_graph':[{'nodes':len(g),'edges':g.number_of_edges(),'density':nx.density(g),
                    'triangles':sum(nx.triangles(g).values())//3,'transitivity':nx.transitivity(g)} for g in projected]}
            atomic_json(dest/'metrics.json',{'condition':condition,'training_seed':seed,'epoch':epoch,
                'optimizer_step':state['optimizer_step'],'sampling_seed':sampling_seed,'generated_count':count,
                'smoke_only':smoke,'reference_ids':manifest['splits']['test'],
                'convention':'All outputs; positive-edge binary copy; biased Gaussian-TV MMD2 sigma1; clustering100 bins',
                'checkpoint_sha256':digest(path),'checkpoint_roles':roles.get(epoch,[]),'seconds':time.perf_counter()-started,
                **metrics,**extra,'validity':validity,'valid_count':sum(x['valid'] for x in validity)})
            atomic_json(dest/'sampling.json',{'seed':sampling_seed,'resets_inside_loop':0,
                        'root_statistics':[list(map(int,row)) for row in roots],'rng':rng})
            print(f'EVALUATED {condition} seed={seed} epoch={epoch}: {count} outputs, valid {sum(x["valid"] for x in validity)}')
        except BaseException:
            if graphs:
                with lzma.open(dest/'partial-generated.pickle.xz','wb') as f:pickle.dump(graphs,f)
            (dest/'failure.log').write_text(traceback.format_exc());raise


def digest_bytes(value):return hashlib.sha256(value).hexdigest()


def aggregate():
    fields=('mmd2_degree','mmd2_clustering','mean_clustering','nodes_mean','mean_degree',
            'density','triangles','transitivity','node_count_wasserstein','valid_count')
    records=[]
    for condition,spec in CONDITIONS.items():
        for seed in spec['seeds']:
            directory=OUT/condition/f'seed{seed}'
            for p in sorted(directory.glob('evaluation/epoch_*/metrics.json')):
                x=json.loads(p.read_text())
                if x.get('smoke_only') or x['generated_count']!=60:continue
                summary=x['generated_summary']
                records.append({'condition':condition,'seed':seed,'epoch':x['epoch'],
                    **{k:(summary[k] if k in summary else x[k]) for k in fields}})
    epochs=sorted({r['epoch'] for r in records})
    sums=[]
    for condition in CONDITIONS:
        for epoch in epochs:
            group=[r for r in records if r['condition']==condition and r['epoch']==epoch]
            if not group:continue
            sums.append({'condition':condition,'epoch':epoch,'completed_seeds':len(group),
                **{k:{'mean':float(np.mean([r[k] for r in group])),
                      'sample_sd':float(np.std([r[k] for r in group],ddof=1)) if len(group)>1 else None} for k in fields}})
    paired=[]
    for epoch in epochs:
        deltas=[]
        for seed in CONDITIONS['imdb-a']['seeds']:
            a=next((r for r in records if r['condition']=='imdb-a' and r['seed']==seed and r['epoch']==epoch),None)
            b=next((r for r in records if r['condition']=='imdb-b' and r['seed']==seed and r['epoch']==epoch),None)
            if a and b:
                delta=b['mmd2_clustering']-a['mmd2_clustering'];deltas.append(delta)
                paired.append({'epoch':epoch,'seed':seed,'B_minus_A_clustering_mmd2':delta})
    pair_summary=[];evolution=[];historical=[]
    for epoch in epochs:
        values=[r['B_minus_A_clustering_mmd2'] for r in paired if r['epoch']==epoch]
        if values:pair_summary.append({'epoch':epoch,'paired_seeds':len(values),'mean':float(np.mean(values)),
            'sample_sd':float(np.std(values,ddof=1)) if len(values)>1 else None})
    for seed in CONDITIONS['imdb-a']['seeds']:
        points=sorted([r for r in paired if r['seed']==seed],key=lambda r:r['epoch'])
        if len(points)>1:
            first=points[0]['B_minus_A_clustering_mmd2'];last=points[-1]['B_minus_A_clustering_mmd2']
            signs=[np.sign(r['B_minus_A_clustering_mmd2']) for r in points]
            evolution.append({'seed':seed,'first_epoch':points[0]['epoch'],'last_epoch':points[-1]['epoch'],
                'first_gap':first,'last_gap':last,'sign_change_observed':bool(min(signs)<0<max(signs)),
                'absolute_gap_change':abs(last)-abs(first),
                'description':'magnitude decreased' if abs(last)<abs(first) else 'magnitude increased' if abs(last)>abs(first) else 'unchanged',
                'caution':'Descriptive sampled checkpoints; no convergence/equivalence claim.'})
    for row in records:
        if row['epoch']!=30:continue
        condition=row['condition'];seed=row['seed']
        oldpath=(ROOT/'reports/ws-multiseed-2026-11-13'/f'p000-seed{seed}-evaluation.json' if condition=='ws0' else
                 ROOT/('reports/imdb-binary' if condition=='imdb-a' else 'reports/imdb-hierarchy-sensitivity')/f'seed{seed}-evaluation.json')
        old=json.loads(oldpath.read_text())
        historical.append({'condition':condition,'seed':seed,'archived_report':str(oldpath.relative_to(ROOT)),
            'new_minus_archived_degree_mmd2':row['mmd2_degree']-old['mmd2_degree'],
            'new_minus_archived_clustering_mmd2':row['mmd2_clustering']-old['mmd2_clustering'],
            'note':'Fresh epoch30 retained separately; never substituted for archived baseline.'})
    atomic_json(OUT/'aggregate.json',{'per_seed':records,'summary':sums,'paired_imdb':paired,
        'paired_summary':pair_summary,'gap_evolution':evolution,'epoch30_vs_historical':historical,
        'interpretation':'Predefined exploratory curves. Never select a best test checkpoint. Null SD means fewer than2 seeds.'})
    for name,data in [('per-seed.csv',records),('paired-imdb.csv',paired)]:
        if data:
            with (OUT/name).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    print(f'Aggregated {len(records)} run/checkpoint evaluations; missing runs remain missing.')


def plot():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    aggregate();results=json.loads((OUT/'aggregate.json').read_text())
    plots=OUT/'plots';plots.mkdir(exist_ok=True)
    for field,title in [('train_loss','Training loss'),('validation_loss','Fixed sampled validation loss')]:
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,(condition,spec) in zip(axes,CONDITIONS.items()):
            for seed in spec['seeds']:
                p=OUT/condition/f'seed{seed}/history.json'
                if p.exists():
                    history=json.loads(p.read_text());rs=[r for r in history if r[field] is not None]
                    ax.plot([r['epoch'] for r in rs],[r[field] for r in rs],label=str(seed))
            ax.set(title=condition,xlabel='Epoch',ylabel=title)
            if ax.lines:ax.legend()
        fig.tight_layout();fig.savefig(plots/f'{field}.png',dpi=180);plt.close(fig)
    for field in ('mmd2_degree','mmd2_clustering','mean_clustering','nodes_mean','density'):
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for condition in CONDITIONS:
            group=[r for r in results['summary'] if r['condition']==condition]
            if not group:continue
            ax=axes[0] if condition=='ws0' else axes[1]
            ax.errorbar([r['epoch'] for r in group],[r[field]['mean'] for r in group],
                yerr=[r[field]['sample_sd'] or 0 for r in group],marker='o',capsize=3,label=condition)
            for seed in CONDITIONS[condition]['seeds']:
                points=[r for r in results['per_seed'] if r['condition']==condition and r['seed']==seed]
                ax.plot([r['epoch'] for r in points],[r[field] for r in points],alpha=.25,linewidth=.8)
        for ax in axes:
            ax.set(xlabel='Epoch',ylabel=field)
            if ax.lines:ax.legend()
        fig.tight_layout();fig.savefig(plots/f'{field}.png',dpi=180);plt.close(fig)
    print(f'Wrote {plots}; individual seeds and mean±sample SD are separate layers.')


def status():
    for condition,spec in CONDITIONS.items():
        for seed in spec['seeds']:
            run=OUT/condition/f'seed{seed}';path=run/'checkpoints/latest.pt'
            if path.exists():
                x=trusted_load(path);print(condition,seed,'epoch',x['epoch'],'step',x['optimizer_step'],
                    'reason',x.get('termination'),'best_epoch',x.get('early_stopping_state',{}).get('best_epoch'),
                    'checkpoints',[p.stem for p in sorted((run/'checkpoints').glob('epoch_*.pt'))])
            else: print(condition,seed,'NOT STARTED')


def main():
    os.chdir(ROOT);torch.set_num_threads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('prepare','status','verify-history','aggregate','plot'):sub.add_parser(name)
    train=sub.add_parser('train');train.add_argument('--condition',choices=CONDITIONS,required=True)
    train.add_argument('--seed',type=int);train.add_argument('--all-seeds',action='store_true')
    train.add_argument('--resume',action='store_true')
    ev=sub.add_parser('evaluate');ev.add_argument('--condition',choices=CONDITIONS,required=True)
    ev.add_argument('--seed',type=int,required=True);ev.add_argument('--epochs',type=int,nargs='+');ev.add_argument('--all-checkpoints',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='status':status()
    elif args.command=='verify-history':check_historical()
    elif args.command=='aggregate':aggregate()
    elif args.command=='plot':plot()
    elif args.command=='train':
        if bool(args.seed)==bool(args.all_seeds):parser.error('Specify exactly one of --seed or --all-seeds')
        check_historical()
        for seed in CONDITIONS[args.condition]['seeds'] if args.all_seeds else [args.seed]:
            result=train_run(args.condition,seed,resume=args.resume)
            if result=='interrupted':break
    elif args.command=='evaluate':
        if args.epochs and args.all_checkpoints:parser.error('Choose --epochs or --all-checkpoints')
        check_historical();evaluate(args.condition,args.seed,args.epochs,all_checkpoints=args.all_checkpoints)

if __name__=='__main__':main()
