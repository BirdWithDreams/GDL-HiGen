"""Step-budgeted SBM training with accumulation and resumable data/RNG state."""

import json
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from model_higen import Graph_Gen_MultiLevels
from utils.higen_data import HigenData
from utils.sbm_monitor import SBMEvaluator, isolated_evaluation, write_json, METRICS
from utils.wandb_logging import track_run


def pack_numpy(state):
    return [state[0],state[1].tolist(),int(state[2]),int(state[3]),float(state[4])]


def unpack_numpy(state):
    return (state[0],np.asarray(state[1],dtype=np.uint32),state[2],state[3],state[4])


class GraphStream:
    def __init__(self, count, seed):
        self.rng = np.random.RandomState(seed)
        self.order = self.rng.permutation(count).tolist()
        self.cursor = 0

    def next(self, size):
        if self.cursor == len(self.order):
            self.order = self.rng.permutation(len(self.order)).tolist()
            self.cursor = 0
        selected = self.order[self.cursor:self.cursor+size]
        if len(selected)!=size:
            raise ValueError('Source graph count must be divisible by physical batch size')
        self.cursor += size
        return selected

    def state_dict(self):
        return {'rng':pack_numpy(self.rng.get_state()),'order':self.order,'cursor':self.cursor}

    def load_state_dict(self, state):
        self.rng.set_state(unpack_numpy(state['rng']))
        self.order, self.cursor = state['order'],state['cursor']


def apply_accumulated_update(model, optimizer, batches):
    """Average equally sized source-graph microbatches, then update once."""
    optimizer.zero_grad(set_to_none=True)
    loss_sum, components, counts = 0., {}, {'source_graphs':0,'community_prefixes':0,'bipart_graphs':0}
    count = len(batches) if hasattr(batches,'__len__') else batches.count
    for batch in batches:
        loss, values = model(batch,return_components=True)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training objective')
        (loss/count).backward()
        loss_sum += float(loss.detach())/count
        for key,value in values.items():
            components[key] = components.get(key,0.)+float(value)/count
        counts['source_graphs'] += max(int(g.bch_hg.max())+1 for g,_,_ in batch if g is not None)
        counts['community_prefixes'] += sum(g.num_graphs for g,_,_ in batch if g is not None)
        counts['bipart_graphs'] += sum(bp.num_graphs for _,bp,_ in batch if bp is not None)
        del batch,loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for name,parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f'Non-finite accumulated gradient: {name}')
    optimizer.step()
    return loss_sum, components, counts


class Microbatches:
    def __init__(self, dataset, stream, count, size, device):
        self.dataset,self.stream,self.count,self.size,self.device = dataset,stream,count,size,device

    def __iter__(self):
        for _ in range(self.count):
            samples = [self.dataset[index] for index in self.stream.next(self.size)]
            yield self.dataset.to_device(self.dataset.collate_fn(samples),self.device)


def checkpoint(path, model, optimizer, state, dataset, stream):
    payload = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'training_state':state,
               'dataset_rng':pack_numpy(dataset.np_rand.get_state()),'stream':stream.state_dict(),
               'python_rng':random.getstate(),'numpy_rng':pack_numpy(np.random.get_state()),
               'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
    temporary = path.with_suffix('.tmp')
    torch.save(payload,temporary)
    temporary.replace(path)


def restore(path, model, optimizer, dataset, stream):
    with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,
                                          torch.nn.parameter.UninitializedBuffer]):
        payload = torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(payload['model'])
    optimizer.load_state_dict(payload['optimizer'])
    dataset.np_rand.set_state(unpack_numpy(payload['dataset_rng']))
    stream.load_state_dict(payload['stream'])
    random.setstate(payload['python_rng'])
    np.random.set_state(unpack_numpy(payload['numpy_rng']))
    torch.set_rng_state(payload['torch_rng'])
    torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return payload['training_state']


def train_suite_worker(config, runner, specification, output, manifest, *, smoke=False, resume=None):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    config.model.max_num_nodes = manifest['common_generation_caps']
    assert max(config.model.max_num_nodes)<=config.dataset.max_num_nodes_all
    runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    dataset = HigenData(config,runner.file_names_train,len(runner.file_names_train),tag='train')
    stream = GraphStream(len(dataset),config.seed)
    model = Graph_Gen_MultiLevels(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(),lr=config.train.lr,weight_decay=config.train.wd)
    # Materialize active lazy layers before RNG-isolated evaluation. The separate
    # dataset keeps the actual training stream/prefix RNG untouched.
    warm = HigenData(config,runner.file_names_train,len(runner.file_names_train),tag='materialize')
    with torch.no_grad():
        model.eval()
        model(warm.to_device(warm.collate_fn([warm[0],warm[1]]),config.device))
    del warm
    state = {'optimizer_step':0,'source_graphs':0,'microsteps':0,'community_prefixes':0,'bipart_graphs':0,
             'phase_index':0,'run_ids':{},'best_nll':None,'history':[],'parent_run_id':None}
    if resume:
        state = restore(resume,model,optimizer,dataset,stream)
    audit = sorted(Path(specification['data_root']).joinpath('audit_validation').glob('*.p'))
    reference = sorted(Path(specification['data_root']).joinpath('small/SBM/model_higen_train_BFSDC_precompute').glob('*.p'))
    if smoke:
        runner.file_names_train = runner.file_names_train[:4]
        runner.file_names_dev = runner.file_names_dev[:4]
        audit, reference = audit[:4],reference[:4]
    evaluator = SBMEvaluator(config,runner,output,reference,audit,
         sampling_seeds=(1234,) if smoke else (1234,2345,3456),generated_count=2 if smoke else 32,
         bootstrap=8 if smoke else 200)
    for index,phase in enumerate(specification['phases']):
        if index<state['phase_index']:
            continue
        phase_id, target = phase['id'],phase['target_steps']
        if state['optimizer_step']>=target:
            state['parent_run_id'] = state['run_ids'].get(phase_id,state['parent_run_id'])
            state['phase_index'] = index+1
            continue
        phase_output = output/phase_id
        phase_output.mkdir(exist_ok=True)
        run_id = state['run_ids'].setdefault(phase_id,uuid.uuid4().hex[:8])
        metadata = {**specification,'phase':phase_id,'smoke_test':smoke,'optimizer_step_target':target,
            'parent_run_id':state['parent_run_id'],'physical_batch_size':2,
            'effective_batch_size':2*specification['accumulation'],'batchnorm_batch_size':2,
            'attention':config.gt.layer_type,'mmd_scale':1000,'metric_step':'optimizer_step',
            'loss_definition':'Mean per-source-graph repository-normalized objective for evaluation; training uses original microbatch objective.',
            'checkpoint_selection':'Minimum original-32-validation mean normalized NLL',
            'data_scaling_changes':'Common 201-column input padding and common generation caps across this suite; released sampler/stopping unchanged.'}
        with track_run('sbm-suite-smoke' if smoke else 'sbm-suite',phase_output,metadata,
                       step_metric='optimizer_step',name=f'{phase_id}-SBM'+('-smoke' if smoke else ''),
                       group=specification['suite'],run_id=run_id,resume='allow') as tracking:
            if tracking is not None and not smoke:
                import wandb
                code = wandb.Artifact(specification['suite']+'-source',type='code',
                                     metadata={'sha256':specification.get('source_archive_sha256')})
                for key in ('source_archive','source_manifest'):
                    code.add_file(specification[key])
                tracking.log_artifact(code)
                data = wandb.Artifact(specification['suite']+'-data-manifest',type='dataset-manifest')
                data.add_file(str(Path(specification['data_root'])/'manifest.json'))
                tracking.log_artifact(data)
            def log(values):
                values = {'optimizer_step':state['optimizer_step'],
                          'baseline_epoch':state['optimizer_step']/64,
                          'epoch':state['source_graphs']/len(dataset),**values}
                if tracking is not None:
                    tracking.log(values)
                with (phase_output/'history.jsonl').open('a') as handle:
                    handle.write(json.dumps(values,allow_nan=False)+'\n')

            def evaluate_and_save():
                values, record = evaluator.evaluate(model,state['optimizer_step'],phase_id)
                filename = phase_output/f'step_{state["optimizer_step"]:09d}.pth'
                row = {'phase':phase_id,'optimizer_step':state['optimizer_step'],'checkpoint':str(filename),
                       'metrics_file':record,'validation_nll':values['validation/nll'],
                       'validation_mmd':{key:values[f'validation/{key}'] for key in METRICS}}
                state['history'].append(row)
                if state['best_nll'] is None or row['validation_nll']<state['best_nll']['validation_nll']:
                    state['best_nll'] = row
                values['selection/best_validation_nll'] = state['best_nll']['validation_nll']
                log(values)
                checkpoint(filename,model,optimizer,state,dataset,stream)
                write_json(output/'latest.json',{'checkpoint':str(filename),'phase':phase_id,
                    'optimizer_step':state['optimizer_step'],'wandb_run_id':run_id,
                    'wandb_url':tracking.url if tracking is not None else None})

            # R9 starts from R5's uninterrupted model/optimizer/data/RNG state.
            # Log the shared boundary, without sampling it a second time.
            if index and state['history'] and state['history'][-1]['optimizer_step']==state['optimizer_step']:
                previous = json.loads(Path(state['history'][-1]['metrics_file']).read_text())
                log(previous['scalars'])
            elif not state['history'] or state['history'][-1]['optimizer_step']!=state['optimizer_step']:
                evaluate_and_save()
            rolling, rolling_components, update_start = [], {}, time.monotonic()
            while state['optimizer_step']<target:
                model.train()
                batches = Microbatches(dataset,stream,specification['accumulation'],2,config.device)
                loss, components, counts = apply_accumulated_update(model,optimizer,batches)
                state['optimizer_step'] += 1
                state['microsteps'] += specification['accumulation']
                for key,value in counts.items():
                    state[key] += value
                rolling.append(loss)
                for key,value in components.items():
                    rolling_components.setdefault(key,[]).append(value)
                step = state['optimizer_step']
                if step%specification['log_every_steps']==0 or step==target:
                    values = {'train/nll':float(np.mean(rolling)),
                        **{f'train/{key}':float(np.mean(values)) for key,values in rolling_components.items()},
                        'progress/source_graphs':state['source_graphs'],'progress/microsteps':state['microsteps'],
                        'progress/community_prefixes':state['community_prefixes'],'progress/bipart_graphs':state['bipart_graphs'],
                        'train/learning_rate':optimizer.param_groups[0]['lr'],
                        'timing/seconds_per_optimizer_update':(time.monotonic()-update_start)/len(rolling)}
                    # Evaluation losses have separate eval_nll aliases so train/nll
                    # can continue to denote the actual training-mode objective.
                    log(values)
                    rolling,rolling_components,update_start = [],{},time.monotonic()
                due = step%specification['evaluate_every_steps']==0 or step in specification['early_evaluation_steps'] or step==target
                if due:
                    evaluate_and_save()
                    update_start = time.monotonic()
            history = state['history']
            ranks = [rankdata([row['validation_mmd'][metric] for row in history]) for metric in METRICS]
            selected = min(zip(np.sum(ranks,axis=0),history),key=lambda item:(item[0],item[1]['optimizer_step']))[1]
            selection = {'phase':phase_id,'final_step':state['optimizer_step'],'best_validation_nll':state['best_nll'],
                         'validation_mmd_rank_selection':selected,'wandb_run_id':run_id,
                         'wandb_url':tracking.url if tracking is not None else None}
            write_json(phase_output/'selection.json',selection)
            if tracking is not None:
                tracking.summary.update({'selected_nll_step':state['best_nll']['optimizer_step'],
                                         'selected_mmd_step':selected['optimizer_step'],'complete':True})
            state['parent_run_id'] = run_id
            state['phase_index'] = index+1
            write_json(output/'milestones.json',{'completed_phase':phase_id,'optimizer_step':state['optimizer_step']})
    write_json(output/'complete.json',{'phases':[phase['id'] for phase in specification['phases']],
                                      'optimizer_step':state['optimizer_step']})
    runner.writer.close()
