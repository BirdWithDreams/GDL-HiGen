"""One arm of the SBM backbone ablation: GraphGPS vs GRIT vs GatedGCN+ (docs/ablation-backbone/PROTOCOL.md).

Adapted from scripts/agent/exp/fidelity-flags-20261116/run_fidelity.py. All arms share the data, split,
source-graph order, prefix-sampling stream, optimizer, budget and evaluation. Only the parent and bipartite
backbones differ, so initial weights and the global torch RNG stream (dropout) cannot match. The
cross-arm barrier checks the data manifest and the data/prefix RNG streams.
"""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config, edict2dict
from utils.graph_helper import PMF_stat_HG
from utils.gnn_model import grit_settings
from utils.higen_data import HigenData
from utils.sbm_monitor import SBMEvaluator, MMDReference, graphs_from_files, write_json
from utils.sbm_steps import GraphStream, Microbatches, apply_accumulated_update, restore, pack_numpy
from utils.wandb_logging import track_run

ARMS = {'graphgps': 'configs/paper_candidate_SBM_higen.yaml',
        'grit': 'configs/ablation_backbone/SBM_higen_grit.yaml',
        'gatedgcnplus': 'configs/ablation_backbone/SBM_higen_gatedgcnplus.yaml',
        # Control added after job 75398: GraphGPS with the community attention mask disabled.
        'graphgps_nomask': 'configs/ablation_backbone/SBM_higen_graphgps_nomask.yaml',
        # Added 2026-11-24: the paper's HiGen-m variant (multinomial leaves, normalised sigmoid), GraphGPS backbone.
        'higen_m': 'configs/ablation_backbone/SBM_higen_m.yaml'}
# Tuning screen (2026-11-24, docs/ablation-backbone/TUNING_PLAN.md): base arm and overridden keys. Values follow
# the GRIT and GNN+ papers' settings for the SBM-generated PATTERN/CLUSTER benchmarks.
TUNING = {'grit_l12': ('grit', {'model.layers_gps': 12}),
          'grit_do01': ('grit', {'model.dropout_gps': 0.1}),
          'grit_attn02': ('grit', {'gt.attn_dropout': 0.2}),
          'gatedgcnplus_l12': ('gatedgcnplus', {'model.layers_gps': 12}),
          'gatedgcnplus_do02': ('gatedgcnplus', {'model.dropout_gps': 0.2}),
          'gatedgcnplus_l16_do02': ('gatedgcnplus', {'model.layers_gps': 16, 'model.dropout_gps': 0.2})}
ARMS.update({arm: f'configs/ablation_backbone/tuning/SBM_{arm}.yaml' for arm in TUNING})
ORIGINAL_ARMS = ['graphgps', 'grit', 'gatedgcnplus']
# The only keys an arm's YAML may change relative to the GraphGPS baseline.
ALLOWED_DIFFERENCES = {'exp_name', 'exp_dir', 'test.test_model_dir', 'grit', 'model.context_parent',
                       'model.gnn_aug_bipart', 'model.mask_bipart_attention', 'model.layer_type_gps', 'gt.layer_type'}
# Extra keys allowed for one arm only: HiGen-m changes the leaf distribution, not the backbone.
ARM_ALLOWED_DIFFERENCES = {'higen_m': {'model.dist', 'model.LP_model'},
                           **{arm: set(overrides) for arm, (_, overrides) in TUNING.items()}}
# Expected (dist, LP_model) per arm; every other arm keeps the Bernoulli-leaf HiGen baseline.
EXPECTED_LEAF = {'higen_m': ('mix_multinomial', 'b10_m142_s1')}
SPLITS = ('validation', 'test')
METRIC_KEYS = ('degree', 'clustering', '4orbits', 'spectral')
STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def durable_write(path, data):
    """Write bytes through one descriptor, fsync it and check the size, then rename into place.

    Added after the 2026-11-22 quota failure, where the network filesystem silently truncated
    checkpoints. Write errors (e.g. EDQUOT) now surface on this descriptor and stop the run, and
    the previous file stays intact.
    """
    path = Path(path)
    temporary = path.with_name(path.name + '.writing')
    with open(temporary, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    if temporary.stat().st_size != len(data):
        raise OSError(f'Short write for {path}: {temporary.stat().st_size} of {len(data)} bytes')
    os.replace(temporary, path)


def durable_checkpoint(path, model, optimizer, state, dataset, stream):
    """Same payload as utils.sbm_steps.checkpoint (read by restore), written durably and verified."""
    payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'training_state': state,
               'dataset_rng': pack_numpy(dataset.np_rand.get_state()), 'stream': stream.state_dict(),
               'python_rng': random.getstate(), 'numpy_rng': pack_numpy(np.random.get_state()),
               'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    data = buffer.getvalue()

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None, 'Serialized checkpoint failed its CRC check'
    durable_write(path, data)


def durable_json(path, value):
    durable_write(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())


def set_rng(value):
    random.setstate(value[0])
    np.random.set_state(value[1])
    torch.set_rng_state(value[2])
    torch.cuda.set_rng_state_all(value[3])


@contextmanager
def preserve_rng():
    value = rng_state()
    try:
        yield
    finally:
        set_rng(value)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def data_streams(dataset, stream):
    """Data order and prefix sampling; shared by every arm (unlike torch RNG used by dropout)."""
    return digest({'dataset': pack_numpy(dataset.np_rand.get_state()), 'stream': stream.state_dict()})


def flatten(value, prefix=''):
    if not isinstance(value, dict):
        return {prefix[:-1]: value}
    out = {}
    for key, item in value.items():
        out.update(flatten(item, f'{prefix}{key}.'))
    return out


def config_differences(raw, baseline, extra=()):
    a, b = flatten(raw), flatten(baseline)
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    allowed = ALLOWED_DIFFERENCES | set(extra)
    return sorted(changed), sorted(k for k in changed if not any(k == p or k.startswith(p + '.') for p in allowed))


class AblationEvaluator(SBMEvaluator):
    def __init__(self, config, runner, output, smoke):
        self.config, self.runner, self.output = config, runner, output
        self.sampling_seeds = (1234,) if smoke else (1234, 2345, 3456)
        self.generated_count, self.bootstrap = (2, 0) if smoke else (40, 0)
        self.loss_files = {'train': runner.file_names_train, 'validation': runner.file_names_dev}
        self.references = {'validation': MMDReference(graphs_from_files(runner.file_names_dev)),
                           'test': MMDReference(graphs_from_files(runner.file_names_test))}
        self.calibration = {}


def match(args, step, evidence):
    folder = args.output / 'matching'
    write_json(folder / f'{args.arm}-{step:06d}.json', evidence)
    if args.reference_matching is not None:
        # Compare with the evidence an earlier job recorded at the same step (same data path required).
        reference = json.loads((args.reference_matching / f'{args.reference_arm}-{step:06d}.json').read_text())
        assert reference == evidence, ('Data stream differs from the reference job', step, reference, evidence)
        print(f'MATCH_REFERENCE_VERIFIED arm={args.arm} step={step}', flush=True)
    if args.no_peer:
        return
    deadline = time.monotonic() + 6 * 3600
    for other in args.peers:
        if other == args.arm:
            continue
        peer = folder / f'{other}-{step:06d}.json'
        while not peer.exists():
            if STOP or time.monotonic() > deadline:
                raise RuntimeError('Peer synchronization stopped or timed out; checkpoints retained')
            time.sleep(1)
        theirs = json.loads(peer.read_text())
        assert theirs == evidence, ('Shared data stream differs between arms', step, other, theirs, evidence)
    print(f'MATCH_VERIFIED arm={args.arm} step={step}', flush=True)


def parameter_counts(model):
    def count(module):
        return sum(p.numel() for p in module.parameters()
                   if not isinstance(p, torch.nn.parameter.UninitializedParameter))
    leaf = model.graph_gen_levels[-1]
    return {'parameters/total': count(model), 'parameters/bipart_backbone': count(leaf.gnn_aug_bipart),
            'parameters/parent_backbone_leaf_level': count(leaf.gnn_parent_mdl)}


def run(args):
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    directory = args.output / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'complete.json').exists():
        print(f'ALREADY_COMPLETE {args.arm}', flush=True)
        return

    baseline = yaml.safe_load(Path(ARMS['graphgps']).read_text())
    raw = yaml.safe_load(Path(ARMS[args.arm]).read_text())
    changed, unexpected = config_differences(raw, baseline, ARM_ALLOWED_DIFFERENCES.get(args.arm, ()))
    assert not unexpected, ('Arm config changes more than the backbone', unexpected)
    raw['seed'] = 1234
    raw['dataset'].update(data_path=str(args.data), max_num_nodes_all=201)
    raw['train'].update(batch_size=2, wd=0., is_resume=False, max_epoch=20,
                        max_optimizer_steps=args.steps, gradient_accumulation_steps=1)
    # Shared, held fixed across arms: corrected parent lookup, released loss reduction and sampler.
    raw['model'].update(fix_parent_lookup=True, fix_loss_reduction=False, fix_gen_prefix_block=False,
                        leaf_stop_inclusive=False, gen_sampler='released')
    config_file = directory / 'training.yaml'
    config_file.write_text(yaml.safe_dump(raw, sort_keys=False))
    config = get_config(str(config_file), exp_dir=str(directory / 'runtime'), tag='training', gpu=0)
    config.use_amp, config.verbose = False, 0
    runner = HiGeN_Runner(config)
    if not args.smoke:
        assert [runner.num_train, runner.num_dev, runner.num_test_gt] == args.expected_split, args.expected_split
    for tag in ('train', 'dev', 'test'):
        ordered = sorted(zip(getattr(runner, f'file_names_{tag}'), getattr(runner, f'graphs_{tag}')))
        setattr(runner, f'file_names_{tag}', [x[0] for x in ordered])
        setattr(runner, f'graphs_{tag}', [x[1] for x in ordered])
    runner.stat_HG_pmf = PMF_stat_HG(runner.graphs_train)
    runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    config.model.stat_HG_pmf = runner.stat_HG_pmf
    config.model.max_num_nodes = [6, 201]
    overrides = TUNING.get(args.arm, (None, {}))[1]
    expected_depth = (overrides.get('model.layers_gps', 8), overrides.get('model.dropout_gps', 0.0),
                      overrides.get('gt.attn_dropout', 0.5))
    assert (config.gt.layers, config.gt.dropout, config.gt.attn_dropout) == expected_depth, \
        ((config.gt.layers, config.gt.dropout, config.gt.attn_dropout), expected_depth)
    assert config.gt.dim_hidden == 128 and config.model.num_mix_component == 20
    assert config.train.lr == .0005 and config.train.optimizer == 'Adam' and not config.train.lr_decay_epoch
    assert (config.model.dist, config.model.LP_model) == EXPECTED_LEAF.get(
        args.arm, ('mix_multinomial+PartBern', 'b10_m12_s1')), (config.model.dist, config.model.LP_model)
    assert config.model.link_cntx_type == 'cat72'
    assert config.dataset.holdout_validation and not config.dataset.is_overwrite_precompute
    expected_backbone = {'graphgps': ('GPSModel_indv', 'GPSModel', 'CustomGatedGCN+BiasedTransformer', True),
                         'grit': ('GRIT_indv', 'GRIT', 'CustomGatedGCN+BiasedTransformer', True),
                         'gatedgcnplus': ('GPSModel_indv', 'GPSModel', 'CustomGatedGCN+None', False),
                         'graphgps_nomask': ('GPSModel_indv', 'GPSModel', 'CustomGatedGCN+BiasedTransformer', False),
                         'higen_m': ('GPSModel_indv', 'GPSModel', 'CustomGatedGCN+BiasedTransformer', True)}
    expected_backbone = expected_backbone[TUNING[args.arm][0] if args.arm in TUNING else args.arm]
    assert (config.model.context_parent, config.model.gnn_aug_bipart, config.gt.layer_type,
            config.model.mask_bipart_attention) == expected_backbone, expected_backbone
    ids = {tag: {g[0].leaf_graph().id for g in getattr(runner, f'graphs_{tag}')} for tag in ('train', 'dev', 'test')}
    split_facts = {'split': args.split_name, 'split_sizes': [runner.num_train, runner.num_dev, runner.num_test_gt],
                   'validation_train_overlap': len(ids['dev'] & ids['train']),
                   'test_train_overlap': len(ids['test'] & ids['train'])}
    assert split_facts['test_train_overlap'] == 0, 'Test graphs must not be in training'
    if not args.smoke:
        assert (split_facts['validation_train_overlap'] > 0) == args.validation_overlaps_train, split_facts
    print('SPLIT', args.arm, json.dumps(split_facts), flush=True)
    hashes = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
              for p in runner.file_names_train + runner.file_names_dev + runner.file_names_test}
    write_json(directory / 'data_manifest.json', hashes)
    effective = edict2dict(config)
    effective.pop('logger', None)
    effective['model'].pop('stat_HG_pmf', None)
    effective.update(deterministic=True, arm=args.arm, changed_from_baseline=changed,
                     torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
                     data_manifest_sha256=digest(hashes), **split_facts)
    write_json(directory / 'effective_configuration.json', effective)
    if args.smoke:
        runner.file_names_train = runner.file_names_train[:4]
        runner.file_names_dev = runner.file_names_dev[:4]
        runner.file_names_test = runner.file_names_test[:4]
    dataset = HigenData(config, runner.file_names_train, len(runner.file_names_train))
    stream = GraphStream(len(dataset), 1234)
    model = Graph_Gen_MultiLevels(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0005, weight_decay=0.)
    warm = HigenData(config, runner.file_names_train, len(runner.file_names_train), tag='materialize')
    with torch.no_grad():
        model.eval()
        model(warm.to_device(warm.collate_fn([warm[0], warm[1]]), config.device))
    del warm
    counts = parameter_counts(model)
    state = {'optimizer_step': 0, 'run_id': None}
    latest = directory / 'latest.json'
    if latest.exists():
        state = restore(json.loads(latest.read_text())['checkpoint'], model, optimizer, dataset, stream)
    evaluator = AblationEvaluator(config, runner, args.output, args.smoke)
    if state['optimizer_step'] == 0:
        # Evaluator construction may use library RNGs; reseed identically in every arm.
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
    else:
        state = restore(json.loads(latest.read_text())['checkpoint'], model, optimizer, dataset, stream)
    if state['run_id'] is None:
        state['run_id'] = hashlib.sha256((str(args.output.resolve()) + '/' + args.arm).encode()).hexdigest()[:8]

    def save(retain=False):
        step = state['optimizer_step']
        file = directory / (f'step_{step:09d}.pth' if retain else 'state_latest.pth')
        durable_checkpoint(file, model, optimizer, state, dataset, stream)
        durable_json(latest, {'checkpoint': str(file), 'optimizer_step': step, 'run_id': state['run_id']})

    save(retain=state['optimizer_step'] == 0)
    data_sha = digest(hashes)
    match(args, state['optimizer_step'], {'data_sha256': data_sha, 'data_streams_sha256': data_streams(dataset, stream)})
    metadata = {'arm': args.arm, 'backbone_changes': changed, 'context_parent': config.model.context_parent,
                'gnn_aug_bipart': config.model.gnn_aug_bipart, 'gt_layer_type': config.gt.layer_type,
                'mask_bipart_attention': config.model.mask_bipart_attention,
                'grit': dict(grit_settings(config)) if args.arm == 'grit' else None,
                'fix_parent_lookup': True, 'seed': 1234, 'train_graphs': runner.num_train, 'batch_size': 2,
                **split_facts,
                'learning_rate': .0005, 'weight_decay': 0., 'target_steps': args.steps,
                'eval_steps': args.eval_steps, 'deterministic': True, **counts}
    training_rng = rng_state()
    with track_run('train', directory, {**metadata, 'smoke': args.smoke}, step_metric='step',
                   name=f'{args.run_prefix}-{args.arm}-seed1234', group=args.group,
                   run_id=state['run_id'], resume='allow') as tracking:
        if tracking is not None:
            write_json(directory / 'wandb.json', {'url': tracking.url, 'run_id': tracking.id})
            tracking.summary.update(counts)
        set_rng(training_rng)

        def log(values):
            row = {'step': state['optimizer_step'], **values,
                   'memory/process_peak_allocated_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3}
            with (directory / 'history.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            if tracking is not None and state['optimizer_step'] > 0:
                with preserve_rng():
                    tracking.log(row)

        def evaluate():
            step = state['optimizer_step']
            before, before_streams = rng_state(), data_streams(dataset, stream)
            evaluation_dir = args.output / args.arm / 'evaluations' / f'step_{step:09d}'
            metrics_file = evaluation_dir / 'metrics.json'
            if metrics_file.exists() and (evaluation_dir / 'generated_graphs.pickle.xz').exists():
                saved = json.loads(metrics_file.read_text())
                assert saved['optimizer_step'] == step and saved['generated_per_seed'] == evaluator.generated_count
                values = saved['scalars']
            else:
                if evaluation_dir.exists():
                    evaluation_dir.rename(evaluation_dir.with_name(evaluation_dir.name + f'-partial-{time.time_ns()}'))
                values, _ = evaluator.evaluate(model, step, args.arm)
            set_rng(before)
            assert before_streams == data_streams(dataset, stream), 'Evaluation changed the training data stream'
            compact = {'loss/train_eval': values['train/eval_nll'], 'loss/validation': values['validation/nll'],
                       'loss/validation_coarse': values['validation/level_0/community_nll'],
                       'loss/validation_leaf': values['validation/leaf_community_nll'] + values['validation/leaf_bipart_nll']}
            for split in SPLITS:
                for metric in METRIC_KEYS:
                    compact[f'{split}/mmd_{metric}_x1000'] = values[f'{split}/mmd_{metric}_x1000']
                    compact[f'{split}/mmd_{metric}_std_x1000'] = values[f'{split}/mmd_{metric}_std_x1000']
            log(compact)
            print(f'EVALUATED arm={args.arm} step={step} validation={compact["loss/validation"]:.6g}', flush=True)

        if state['optimizer_step'] in args.eval_steps:
            evaluate()  # resumed at an evaluation step; a finished evaluation is reloaded
        rolling = []
        while state['optimizer_step'] < args.steps:
            model.train()
            loss, components, _ = apply_accumulated_update(model, optimizer, Microbatches(dataset, stream, 1, 2, config.device))
            state['optimizer_step'] += 1
            rolling.append(loss)
            step = state['optimizer_step']
            if step % 64 == 0 or step == args.steps or STOP:
                save(retain=step in args.eval_steps)
                log({'loss/train': float(np.mean(rolling))})
                rolling = []
                print(f'TRAIN arm={args.arm} step={step}', flush=True)
                if STOP:
                    if tracking is not None:
                        tracking.summary['stopped_at_step'] = step
                    raise SystemExit(130)
                match(args, step, {'data_sha256': data_sha, 'data_streams_sha256': data_streams(dataset, stream)})
            if step in args.eval_steps:
                save(retain=True)
                evaluate()
        save(retain=True)
        if tracking is not None:
            tracking.summary['complete'] = True
        write_json(directory / 'complete.json', {'step': state['optimizer_step'], 'run_id': state['run_id'], **counts})
    runner.writer.close()
    print(f'COMPLETE arm={args.arm} steps={args.steps}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=list(ARMS), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--group', default='sbm-backbone-ablation-seed1234-20261117')
    parser.add_argument('--steps', type=int, default=96000)
    parser.add_argument('--eval-steps', type=int, nargs='+', default=list(range(3200, 96001, 3200)))
    parser.add_argument('--expected-split', type=int, nargs=3, default=[128, 32, 40],
                        help='train/validation/test sizes; checked except under --smoke')
    parser.add_argument('--split-name', default='local-disjoint-seed1234')
    parser.add_argument('--validation-overlaps-train', action='store_true',
                        help='the split is expected to reuse training graphs for validation (released split)')
    parser.add_argument('--run-prefix', default='backbone')
    parser.add_argument('--peers', nargs='+', default=ORIGINAL_ARMS,
                        help='arms running concurrently in this allocation (cross-arm barrier)')
    parser.add_argument('--reference-matching', type=Path,
                        help='matching/ folder of an earlier job; every barrier step must equal its record')
    parser.add_argument('--reference-arm', default='graphgps')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--no-peer', action='store_true')
    parsed = parser.parse_args()
    assert parsed.steps in parsed.eval_steps, '--steps must be one of --eval-steps'
    run(parsed)
