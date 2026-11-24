"""Frozen-checkpoint diagnostic; no optimizer, training, W&B, or source edits."""
import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import pickle
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['WANDB_MODE'] = 'disabled'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
import torch
import yaml
from easydict import EasyDict
from model_higen import Graph_Gen_MultiLevels, Edge_Link_Prediction, EPS
from utils.arg_helper import update_config_with_defaults
from utils.graph_helper import PMF_stat_HG, HG
from utils.higen_data import HigenData
from utils.sbm_monitor import MMDReference, graph_features, graphs_from_files

OUT = Path(__file__).resolve().parent
HASHES = {
 'R1-early':'c385d1e070dc78aa0205e9ea3b27d5603e35863cef8e72bdc3261088812c6642',
 'R1-final':'61af6bddcc08c5fcf869704334604136ab43134dce19b52f902bf84a70ab4db9',
 'R2-final':'3b553413198a3531a4ac9beffc74f78e8643481691f213b35044e9be7acbbf71',
 'R5-final':'c2886fc5846e8288bdf61acc0b499ba054454d682c3d027e3d7ea0032a63e465',
 'R9-273600':'46a0c7ab5556df164bb2e3986e8e6fd6e8df9049841131013f7b11892dd2e7a7',
 'R10-38400':'98a6984c4a1f9d9c056973ed0fd9182c129554cc2199bd09cef677928ed11e2f',
}
ORIGINAL = Edge_Link_Prediction.get_parent_context_of_node


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed(value=1234):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


@contextmanager
def lookup(corrected, counts):
    def measured(self, g_batch, parent_graph):
        ids = g_batch.parent_node_id[g_batch.ptr[:-1]]
        assert (g_batch.ptr.diff() > 0).all()
        assert torch.equal(g_batch.parent_node_id, torch.repeat_interleave(ids, g_batch.ptr.diff()))
        assert ids.min() >= 0 and ids.max() < parent_graph.num_nodes
        counts['calls'] = counts.get('calls', 0) + 1
        counts['prefixes'] = counts.get('prefixes', 0) + ids.numel()
        counts['wrong_indices'] = counts.get('wrong_indices', 0) + int((ids != g_batch.part_id).sum())
        # Retain every other operation from the released function verbatim.
        result = ORIGINAL(self, g_batch, parent_graph)
        if corrected:
            context = torch.stack([g_batch.remaining_weight, g_batch.all_weight,
                                   g_batch.num_nodes_aug_graph], dim=1)
            result = (*result[:3], torch.cat([parent_graph.x[ids, :], context], dim=1))
        return result
    Edge_Link_Prediction.get_parent_context_of_node = measured
    try:
        yield
    finally:
        Edge_Link_Prediction.get_parent_context_of_node = ORIGINAL


def configure():
    snapshot = json.loads((ROOT/'exp/reproducibility-analysis-20261111/live_piz_snapshot.json').read_text())
    config = update_config_with_defaults(EasyDict(yaml.safe_load(snapshot['runs']['R1']['training_yaml'])))
    config.logger = logging.getLogger('lookup-diagnostic')
    config.verbose = 0
    config.device = 'cuda:0'
    config.use_amp = False
    config.model.num_levels = config.dataset.num_levels
    config.model.max_num_nodes = [6, 201]
    config.model.temperature = 1
    config.dataset.data_path = str(ROOT/'data/paper_candidates')
    files = {split:sorted((ROOT/f'data/paper_candidates/SBM/model_higen_{tag}_BFSDC_precompute').glob('*.p'))
             for split,tag in [('train','train'),('validation','dev')]}
    graphs = [pickle.loads(f.read_bytes()) for f in files['train']]
    config.model.stat_HG_pmf = PMF_stat_HG(graphs)
    config.model.stat_HG_pmf.compute_stat_of_degree(graphs)
    return config,files


def model_digest(model):
    digest = hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode())
        if isinstance(value, (torch.nn.parameter.UninitializedParameter, torch.nn.parameter.UninitializedBuffer)):
            digest.update(b'uninitialized')
        else:
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def forward(model, dataset, samples, indices, corrected, *, full=False):
    seed()
    # The coarse-only probe must not copy/collate/transfer the unused leaf graphs.
    levels = dataset.num_levels
    try:
        dataset.num_levels = levels if full else 1
        selected = [copy.deepcopy(samples[i] if full else samples[i][:1]) for i in indices]
        batch = dataset.to_device(dataset.collate_fn(selected), 'cuda:0')
    finally:
        dataset.num_levels = levels
    g = batch[0][0]
    captured = {'source':g.bch_hg.cpu().clone(), 'part':g.part_id.cpu().clone(),
                'remaining':g.remaining_weight.cpu().clone(), 'cutself':g.cutself_weight.cpu().clone()}
    head = model.graph_gen_levels[0].link_pred_part
    old_forward,old_avg = head.model_linkpred.forward,head.get_nll_avg_level
    def output(*args, **kwargs):
        result = old_forward(*args, **kwargs)
        (bn,sl),mn,alpha,bn_type,mn_type = result
        assert bn_type == 'logit' and mn_type == 'logit'
        captured.update(bn=bn.detach().cpu().clone(), self=sl.detach().cpu().clone(),
                        mn=mn.detach().cpu().clone(), alpha=alpha.detach().cpu().clone())
        return result
    def average(nll, g_batch, part_bipart, **kwargs):
        captured['prefix_nll'] = nll.detach().cpu().clone()
        weight = (g_batch.num_nodes_of_part * g_batch.num_parts_inlevel / g_batch.num_leafedges).cpu()
        captured['normalized_prefix_nll'] = captured['prefix_nll'] * weight
        return old_avg(nll,g_batch,part_bipart,**kwargs)
    head.model_linkpred.forward,head.get_nll_avg_level = output,average
    counts = {}
    try:
        with torch.no_grad(), lookup(corrected,counts):
            if full:
                loss,components = model(batch,return_components=True)
                captured['components'] = {k:float(v) for k,v in components.items()}
            else:
                loss,_,_ = model.graph_gen_levels[0].forward(*batch[0])
            captured['loss'] = float(loss)
    finally:
        head.model_linkpred.forward,head.get_nll_avg_level = old_forward,old_avg
    captured['counts'] = counts
    captured['graph_nll'] = []
    for index in range(len(indices)):
        values = captured['normalized_prefix_nll'][captured['source']==index]
        # Exact repository part reduction for one coarse community; outer graph average omitted.
        captured['graph_nll'].append(float(values.sum() / (EPS+len(values)) / (EPS+1)))
    return captured


def differences(a,b,mask):
    aa,ba = a['alpha'][mask].softmax(-1),b['alpha'][mask].softmax(-1)
    ab,bb = a['bn'][mask].sigmoid(),b['bn'][mask].sigmoid()
    ass,bss = a['self'][mask].sigmoid(),b['self'][mask].sigmoid()
    ia,ib = aa.argmax(-1),ba.argmax(-1)
    ca,cb = ab.gather(1,ia[:,None]).squeeze(1),bb.gather(1,ib[:,None]).squeeze(1)
    return {
        'mixture_tv':(aa-ba).abs().sum(-1).div(2).tolist(),
        'mixture_argmax_changed':(ia != ib).float().tolist(),
        'binomial_component_probability_abs':(ab-bb).abs().flatten().tolist(),
        'self_component_probability_abs':(ass-bss).abs().flatten().tolist(),
        'selected_count_probability_abs':(ca-cb).abs().tolist(),
        'selected_count_expectation_abs':((ca-cb).abs()*a['remaining'][mask]).tolist(),
        'mixture_count_expectation_abs':(((aa*ab).sum(-1)-(ba*bb).sum(-1)).abs()*a['remaining'][mask]).tolist(),
        'multinomial_logits_abs':(a['mn'][:,mask,:]-b['mn'][:,mask,:]).abs().flatten().tolist(),
    }


def summarize(values):
    a = np.asarray(values,dtype=float)
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p95':float(np.quantile(a,.95)),'max':float(a.max())}


def coarse_probe(model,dataset,samples,files):
    singles = [forward(model,dataset,samples,[i],False) for i in range(len(samples))]
    order = np.random.default_rng(20261111).permutation(len(samples)).tolist()
    all_diffs,records = {},[]
    batch_losses = {'original':[],'corrected':[]}
    invariance = {'corrected_vs_single_alpha_max':0.,'corrected_vs_single_bn_max':0.,
                  'first_graph_original_vs_corrected_max':0.}
    for left,right in zip(order[::2],order[1::2]):
        for indices in ([left,right],[right,left]):
            a = forward(model,dataset,samples,indices,False)
            b = forward(model,dataset,samples,indices,True)
            batch_losses['original'].append(a['loss'])
            batch_losses['corrected'].append(b['loss'])
            mask = a['source']==1
            diff = differences(a,b,mask)
            for key,values in diff.items():
                all_diffs.setdefault(key,[]).extend(values)
            for slot,index in enumerate(indices):
                sel = a['source']==slot
                for key,tag in [('alpha','alpha'),('bn','bn')]:
                    invariance[f'corrected_vs_single_{tag}_max'] = max(
                        invariance[f'corrected_vs_single_{tag}_max'],
                        float((b[key][sel]-singles[index][key]).abs().max()))
                if slot == 0:
                    invariance['first_graph_original_vs_corrected_max'] = max(
                        invariance['first_graph_original_vs_corrected_max'],
                        float((a['alpha'][sel]-b['alpha'][sel]).abs().max()),
                        float((a['bn'][sel]-b['bn'][sel]).abs().max()))
                else:
                    records.append({'file':str(files[index]),'partner':str(files[indices[0]]),
                                    'single_nll':singles[index]['graph_nll'][0],
                                    'original_second_nll':a['graph_nll'][1],
                                    'corrected_second_nll':b['graph_nll'][1],
                                    'prefix_count':int(mask.sum()),
                                    'mixture_argmax_changed':sum(diff['mixture_argmax_changed'])})
    return {'graphs':len(samples),'prefixes_second_slot':len(all_diffs['mixture_tv']),
            'coarse_batch_nll':{k:float(np.mean(v)) for k,v in batch_losses.items()},
            'coarse_second_slot_nll':{k:float(np.mean([r[k] for r in records]))
                                   for k in ('single_nll','original_second_nll','corrected_second_nll')},
            'changes_second_slot':{k:summarize(v) for k,v in all_diffs.items()},
            'invariance':invariance,'per_graph':records,
            'nll_abs_change':summarize([abs(r['corrected_second_nll']-r['original_second_nll']) for r in records]),
            'fraction_nll_improved':float(np.mean([r['corrected_second_nll']<r['original_second_nll'] for r in records]))}


def full_probe(model,dataset,samples,files):
    records = []
    for i in range(len(samples)):
        a = forward(model,dataset,samples,[i],False,full=True)
        b = forward(model,dataset,samples,[i],True,full=True)
        records.append({'file':str(files[i]),'original_nll':a['loss'],'corrected_nll':b['loss'],
                        'original_components':a['components'],'corrected_components':b['components'],
                        'index_mismatches':a['counts']['wrong_indices'],
                        'head_max_abs':max(float((a[k]-b[k]).abs().max()) for k in ('bn','alpha','mn','self'))})
    paired = []
    for i in range(0,min(8,len(samples)),2):
        a = forward(model,dataset,samples,[i,i+1],False,full=True)
        b = forward(model,dataset,samples,[i,i+1],True,full=True)
        paired.append({'original_nll':a['loss'],'corrected_nll':b['loss'],
                       'original_components':a['components'],'corrected_components':b['components']})
    return {'graphs':len(records),'original_nll':float(np.mean([r['original_nll'] for r in records])),
            'corrected_nll':float(np.mean([r['corrected_nll'] for r in records])),
            'max_abs_nll_change':max(abs(r['original_nll']-r['corrected_nll']) for r in records),
            'max_abs_coarse_head_change':max(r['head_max_abs'] for r in records),
            'per_graph':records,'paired_full_model':paired}


def graph_signature(hierarchy):
    return [{'nodes':sorted(g.nodes()),'edges':sorted((min(u,v),max(u,v),float(d.get('edge_weight',1)))
             for u,v,d in g.edges(data=True))} for g in hierarchy]


def generate_probe(model,config,files,count,name):
    outputs,lookups = {},{}
    for policy in ('original','corrected'):
        seed()
        roots = config.model.stat_HG_pmf.sample2(count)
        graphs,counts = [],{}
        with torch.no_grad(),lookup(policy=='corrected',counts):
            for index,(levels,nodes,weight,edges) in enumerate(roots):
                root = HG.make_root_graph(num_leafnodes=nodes,sum_leafedges=weight,num_leafedges=edges,
                                         n_levels=levels,hg_name=f'lookup-{index}').to(config.device)
                graphs.append(model.generate([root])[0].to_networkx(level='all'))
        outputs[policy],lookups[policy] = graphs,counts
    identical = [graph_signature(a)==graph_signature(b) for a,b in zip(outputs['original'],outputs['corrected'])]
    reference = MMDReference(graphs_from_files(files))
    features = {k:graph_features([h[-1] for h in v]) for k,v in outputs.items()}
    scores = {k:{m:1000*x for m,x in reference.compare(v)[0].items()} for k,v in features.items()}
    with (OUT/f'{name}-generated.pkl').open('wb') as handle:
        pickle.dump(outputs,handle)
    return {'count':count,'seed':1234,'root_prior':'fixed original 128 training graphs for both policies and all checkpoints',
            'identical_hierarchies':sum(identical),'all_identical':all(identical),
            'lookups':lookups,'validation_mmd_x1000':scores}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints',nargs='+',default=list(HASHES))
    parser.add_argument('--train-limit',type=int,default=128)
    parser.add_argument('--validation-limit',type=int,default=32)
    parser.add_argument('--generate',type=int,default=8)
    parser.add_argument('--suffix',default='')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    config,files = configure()
    dataset, samples = {},{}
    for split,limit in [('train',args.train_limit),('validation',args.validation_limit)]:
        files[split] = files[split][:limit]
        assert len(files[split])%2 == 0
        dataset[split] = HigenData(config,files[split],len(files[split]),tag='lookup')
        seed()
        samples[split] = [dataset[split][i] for i in range(len(files[split]))]
    for name in args.checkpoints:
        started = time.time()
        path = OUT/'checkpoints'/f'{name}.pth'
        assert sha(path) == HASHES[name],f'Checkpoint hash mismatch: {name}'
        model = Graph_Gen_MultiLevels(config).to(config.device).eval()
        with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,torch.nn.parameter.UninitializedBuffer]):
            payload = torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(payload['model'],strict=True)
        step = payload['training_state']['optimizer_step']
        del payload
        # Materialize any remaining active lazy modules, then verify read-only evaluation.
        forward(model,dataset['validation'],samples['validation'],[0],False,full=True)
        before = model_digest(model)
        result = {'checkpoint':name,'step':step,'checkpoint_sha256':HASHES[name],
                  'torch':torch.__version__,'device':torch.cuda.get_device_name(),
                  'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                  'physical_batch_size':2,'generation_caps':[6,201],'input_padding':201,
                  'source_sha256':{p:sha(ROOT/p) for p in ('model_higen.py','utils/higen_data.py','utils/sbm_monitor.py')},
                  'data_sha256':{str(p):sha(p) for paths in files.values() for p in paths}}
        print(f'{name} loaded at step {step}',flush=True)
        for split in ('train','validation'):
            result[split] = coarse_probe(model,dataset[split],samples[split],files[split])
            print(f'{name} {split}: {result[split]["coarse_batch_nll"]}',flush=True)
        result['full_validation'] = full_probe(model,dataset['validation'],samples['validation'],files['validation'])
        print(f'{name} full validation delta={result["full_validation"]["max_abs_nll_change"]}',flush=True)
        (OUT/f'{name}{args.suffix}-partial.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        if args.generate:
            result['generation'] = generate_probe(model,config,files['validation'],args.generate,name+args.suffix)
            print(f'{name} generated identical {result["generation"]["identical_hierarchies"]}/{args.generate}',flush=True)
        result['model_unchanged'] = before == model_digest(model)
        assert result['model_unchanged']
        assert sha(path)==HASHES[name]
        result['seconds'] = time.time()-started
        (OUT/f'{name}{args.suffix}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(f'{name} COMPLETE {result["seconds"]:.1f}s',flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
