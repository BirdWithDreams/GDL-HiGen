"""Bounded engineering tests only; never a 100-update/scientific experiment."""
import copy
import csv
import hashlib
import io
import json
import lzma
from pathlib import Path
import pickle
import random
import tempfile
import time
import unittest
from contextlib import redirect_stdout

import networkx as nx
import numpy as np
import torch
from scripts import protocol_training as training
from scripts import protocol_metrics as metrics

torch.set_num_threads(1)


class TinyData:
    def __init__(self,n=7):self.n=n;self.np_rand=np.random.RandomState(17)
    def __len__(self):return self.n
    def __getitem__(self,i):return torch.tensor([i/10,self.np_rand.rand(),1.],dtype=torch.float32)
    def collate_fn(self,rows):return torch.stack(rows)
    def to_device(self,batch,device):return batch.to(device)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.linear=torch.nn.Linear(3,2);self.drop=torch.nn.Dropout(.25)
        self.register_buffer('ticks',torch.tensor(0))
    def forward(self,x):
        self.ticks.add_(1)
        return self.drop(self.linear(x)).square().mean()+0*(random.random()+np.random.rand())


def equal_state(a,b):
    if isinstance(a,torch.nn.parameter.UninitializedParameter):return isinstance(b,type(a))
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return a==b


def settings(**kw):
    s=dict(max_updates=5,seed=123,batch_size=2,lr=.001,validation_every_updates=2,
           checkpoint_every_updates=1,checkpoint_steps=[2,5],schedule={'name':'warmup_cosine','warmup_updates':1,'min_lr_ratio':.2})
    s.update(kw);return s


def tiny_run(path,options=None,resume=False,interrupt=None,model=None):
    torch.manual_seed(51);model=model or TinyModel()
    with redirect_stdout(io.StringIO()):
        result=training.train_fixed(model,TinyData(),TinyData(4),options or settings(),path,{'fixture':'tiny-v1'},
                                    resume=resume,interrupt_after=interrupt)
    return model,result


class FixedStepTests(unittest.TestCase):
    def test_exact_mid_epoch_stop_and_checkpoint_contents(self):
        with tempfile.TemporaryDirectory() as t:
            _,result=tiny_run(t)
            state=training.trusted_load(Path(t)/'checkpoints/final.pt')
            self.assertEqual(result,dict(reason='fixed_update_budget',optimizer_step=5))
            self.assertEqual(state['sampler']['epoch'],1);self.assertEqual(state['sampler']['cursor'],2)
            self.assertEqual(state['scheduler']['completed'],5);self.assertFalse(state['early_stopping'])
            self.assertEqual(len(state['history']),5)
            self.assertTrue(all(k in state for k in ['model','optimizer','scheduler','rng','sampler','initialization','parameters']))

    def test_resume_bitwise_and_designated_preservation(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            tiny_run(a);tiny_run(b,interrupt=2)
            selected=Path(b)/'checkpoints/step_00000002.pt';before=training.digest(selected)
            _,result=tiny_run(b,resume=True)
            x=training.trusted_load(Path(a)/'checkpoints/final.pt');y=training.trusted_load(Path(b)/'checkpoints/final.pt')
            for k in ['model','optimizer','scheduler','rng','sampler']:self.assertTrue(equal_state(x[k],y[k]),k)
            for xrow,yrow in zip(x['history'],y['history']):
                for key in xrow:
                    if 'seconds' not in key:self.assertEqual(xrow[key],yrow[key],key)
            self.assertEqual(training.digest(selected),before)
            _,already=tiny_run(b,resume=True);self.assertEqual(already['reason'],'already_complete')
            self.assertEqual(training.digest(selected),before)

    def test_budget_not_controlled_by_flat_validation(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as t,patch.object(training,'validate_loss',return_value=7.):
            _,result=tiny_run(t,settings(validation_every_updates=1))
            self.assertEqual(result['optimizer_step'],5)

    def test_completed_resume_recovers_missing_final_without_updates(self):
        with tempfile.TemporaryDirectory() as t:
            tiny_run(t);root=Path(t);before=training.trusted_load(root/'checkpoints/latest.pt')
            (root/'checkpoints/final.pt').unlink();(root/'completion.json').unlink()
            (root/'checkpoints/step_00000005.pt').unlink()
            _,result=tiny_run(t,resume=True)
            self.assertEqual(result['reason'],'already_complete')
            after=training.trusted_load(root/'checkpoints/final.pt')
            self.assertTrue(equal_state(before,after));self.assertTrue((root/'completion.json').exists())
            self.assertTrue((root/'checkpoints/step_00000005.pt').exists())

    def test_abrupt_failure_replays_only_uncommitted_updates(self):
        class FailOnFourth(TinyModel):
            def forward(self,x):
                value=super().forward(x)
                if self.training and int(self.ticks)==4:raise RuntimeError('fixture abrupt failure')
                return value
        options=settings(checkpoint_every_updates=2)
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            tiny_run(a,options)
            torch.manual_seed(51)
            with self.assertRaisesRegex(RuntimeError,'abrupt failure'):tiny_run(b,options,model=FailOnFourth())
            self.assertEqual(training.trusted_load(Path(b)/'checkpoints/latest.pt')['optimizer_step'],2)
            tiny_run(b,options,resume=True)
            x=training.trusted_load(Path(a)/'checkpoints/final.pt');y=training.trusted_load(Path(b)/'checkpoints/final.pt')
            for key in ['model','optimizer','rng','sampler']:self.assertTrue(equal_state(x[key],y[key]),key)
            self.assertIn('rollback_uncommitted_log_tail',(Path(b)/'events.jsonl').read_text())

    def test_identity_and_settings_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            tiny_run(t,interrupt=2)
            with self.assertRaises(ValueError):tiny_run(t,settings(lr=.01),resume=True)
            with self.assertRaises(FileExistsError):tiny_run(t)

    def test_competing_run_cannot_write_metadata_before_lock(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with training.run_lock(root):
                with self.assertRaisesRegex(RuntimeError,'Another process'):
                    training.train_fixed(TinyModel(),TinyData(),TinyData(4),settings(),root,{'fixture':'lock'},
                                         metadata={'initialization.json':{'forbidden':True}})
            self.assertFalse((root/'initialization.json').exists());self.assertFalse((root/'identity.json').exists())

    def test_gradient_logging_and_optional_clipping(self):
        for clip in [None,.0001]:
            with tempfile.TemporaryDirectory() as t:
                tiny_run(t,settings(gradient_clip_norm=clip))
                state=training.trusted_load(Path(t)/'checkpoints/final.pt')
                for row in state['history']:
                    self.assertGreater(row['gradient_norm_pre_clip'],0)
                    if clip is None:self.assertEqual(row['gradient_norm_pre_clip'],row['gradient_norm_post_clip'])
                    else:self.assertLessEqual(row['gradient_norm_post_clip'],clip+1e-8)

    def test_schedule_values_and_restore(self):
        optimizer=torch.optim.Adam(TinyModel().parameters(),lr=1.)
        schedule=training.UpdateSchedule(optimizer,dict(name='warmup_cosine',warmup_updates=2,min_lr_ratio=.1),6)
        self.assertEqual(schedule.apply(1),.5);self.assertEqual(schedule.apply(2),1.)
        state=schedule.state_dict();other=training.UpdateSchedule(optimizer,state['settings'],6);other.load_state_dict(state)
        self.assertEqual(schedule.apply(3),other.apply(3));self.assertAlmostEqual(other.apply(6),.1)
        const=training.UpdateSchedule(optimizer,dict(name='constant'),6)
        self.assertEqual(const.apply(1),const.apply(6))

    def test_validation_restores_parameters_buffers_modes_and_rng(self):
        model=TinyModel();model.train();data=TinyData(4)
        before=copy.deepcopy(model.state_dict());rng=training.rng_state(data)
        a=training.validate_loss(model,data,2,100);b=training.validate_loss(model,data,2,100)
        self.assertEqual(a,b);self.assertTrue(model.training)
        self.assertTrue(equal_state(before,model.state_dict()));self.assertTrue(equal_state(rng,training.rng_state(data)))

    def test_validation_rejects_new_lazy_without_materializing(self):
        class Lazy(torch.nn.Module):
            def __init__(self):super().__init__();self.layer=torch.nn.LazyLinear(2)
            def forward(self,x):return self.layer(x).square().mean()
        m=Lazy()
        with self.assertRaisesRegex(RuntimeError,'Validation attempted'):training.validate_loss(m,TinyData(2),2,12)
        self.assertIsInstance(m.layer.weight,torch.nn.parameter.UninitializedParameter)

    def test_nonfinite_validation_is_failure_and_restores_rng(self):
        class Broken(TinyModel):
            def forward(self,x):return super().forward(x)*float('inf')
        m=Broken();data=TinyData(4);state=copy.deepcopy(m.state_dict());rng=training.rng_state(data)
        with self.assertRaises(FloatingPointError):training.validate_loss(m,data,2,100)
        self.assertTrue(equal_state(state,m.state_dict()));self.assertTrue(equal_state(rng,training.rng_state(data)))

    def test_nonfinite_loss_and_gradient_leave_durable_step_intact(self):
        class Broken(TinyModel):
            def forward(self,x):return super().forward(x)*float('nan')
        for m in [Broken(),TinyModel()]:
            if not isinstance(m,Broken):m.linear.weight.register_hook(lambda g:torch.full_like(g,float('nan')))
            with tempfile.TemporaryDirectory() as t:
                with self.assertRaises(FloatingPointError):tiny_run(t,model=m)
                self.assertEqual(training.trusted_load(Path(t)/'checkpoints/latest.pt')['optimizer_step'],0)
                self.assertTrue((Path(t)/'failures.jsonl').is_file())

    def test_permutation_cursor_and_rng_roundtrip(self):
        a=training.BatchStream(7,2,99);seen=[]
        for _ in range(2):idx=a.indices();seen+=idx;a.commit(len(idx))
        b=training.BatchStream(7,2,99,a.state_dict())
        for _ in range(6):
            self.assertEqual(a.indices(),b.indices());a.commit(len(a.indices()));b.commit(len(b.indices()))
        self.assertEqual(len(set(seen)),4)


def hierarchy(graph):
    leaf=graph.copy();nx.set_edge_attributes(leaf,1.,'edge_weight');nx.set_node_attributes(leaf,0,'part_id_of_node')
    coarse=nx.Graph();coarse.add_node(0,child_nodes=list(leaf));coarse.add_edge(0,0,edge_weight=float(leaf.number_of_edges()))
    return [coarse,leaf]


class MetricTests(unittest.TestCase):
    def test_psd_nonnegative_and_original_counterexample_preserved(self):
        a=nx.Graph();a.add_nodes_from(range(4));a.add_edge(2,3)
        b=nx.complete_graph(4);b.remove_edge(0,1)
        c=nx.Graph();c.add_nodes_from(range(6));c.add_edges_from([(0,1),(1,2),(2,0)])
        d=nx.cycle_graph(4);d.add_edges_from((i,i+4) for i in range(4))
        self.assertLess(metrics.histogram_mmd([a,b],[c,d],'degree'),-.15)
        self.assertGreater(metrics.psd_mmd2([a,b],[c,d],'degree'),0)
        for kind in ['degree','clustering']:
            graphs=[a,b,c,d,nx.path_graph(8),nx.complete_graph(6)]
            vectors=metrics.histograms(graphs,kind);gram=metrics.laplacian_tv_gram(vectors)
            self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(),-1e-12)
            for i in range(1,6):self.assertGreaterEqual(metrics.psd_mmd2(graphs[:i],graphs[i:],kind),-1e-12)
            self.assertAlmostEqual(metrics.psd_mmd2(graphs,graphs,kind),0.,places=12)

    def test_metric_formula_projection_and_histogram_consistency(self):
        a,b=nx.path_graph(4),nx.cycle_graph(6)
        vectors=metrics.histograms([a,b],'degree');expected=2-2*np.exp(-np.abs(vectors[0]-vectors[1]).sum()/2)
        self.assertAlmostEqual(metrics.psd_mmd2([a],[b],'degree'),expected)
        leaves=[hierarchy(a),hierarchy(b)];original=pickle.dumps(leaves)
        r=metrics.evaluate_graphs([a,b],leaves)
        self.assertEqual(pickle.dumps(leaves),original);self.assertEqual(r['hierarchy_valid_count'],2)
        self.assertEqual(r['nodes']['wasserstein_1'],0)
        self.assertAlmostEqual(r['historical_gaussian_squared_tv_mmd2_degree'],metrics.histogram_mmd([a,b],[a,b],'degree'))

    def test_invalid_hierarchy_retained_and_empty_not_filtered(self):
        h=hierarchy(nx.path_graph(4));h[0][0][0]['edge_weight']=99.
        r=metrics.evaluate_graphs([nx.path_graph(4)],[h])
        self.assertEqual(r['hierarchy_valid_count'],0);self.assertEqual(r['generated_count'],1)
        self.assertEqual(r['psd_mmd2_degree'],0)
        invalid=metrics.evaluate_graphs([nx.path_graph(4)],[[nx.Graph(),nx.Graph()]])
        self.assertEqual(invalid['generated_count'],1);self.assertIn('metrics_unavailable',invalid)

    def test_unpaired_size_error_and_units(self):
        r=metrics.evaluate_graphs([nx.path_graph(3),nx.path_graph(5)],[nx.path_graph(4),nx.path_graph(4)],hierarchical=False)
        self.assertEqual(r['nodes']['absolute_mean_difference'],0);self.assertEqual(r['nodes']['wasserstein_1'],1)
        self.assertEqual(r['scalar_units']['nodes'],'nodes')

    def test_training_only_baseline_reproducibility_and_rigid_graph(self):
        train=[nx.complete_graph(5),nx.cycle_graph(8)];ids=[101,102]
        a,ma=metrics.random_baselines(train,ids,71,3);b,mb=metrics.random_baselines(train,ids,71,3)
        self.assertEqual(ma,mb)
        for method in a:
            self.assertEqual([sorted(g.edges()) for g in a[method]],[sorted(g.edges()) for g in b[method]])
        for row,g in zip(ma['draws'],a['degree_switch_train']):
            source=train[ids.index(row['training_source_id'])];self.assertEqual(dict(g.degree()),dict(source.degree()))
        _,rigid=metrics.random_baselines([train[0]],[101],71,2)
        self.assertTrue(all(r['accepted']==0 for r in rigid['draws']))

    def test_sampling_metadata_rejects_rng_reset_and_nontraining_roots(self):
        fitting={'root_statistics':[[2,3,2,4]],'source_ids':[1]}
        metadata=dict(seed=3,resets_inside_loop=0,root_statistics=[[2,3,2,4]],rng=[dict(torch_before='a',torch_after='b')])
        metrics.validate_sampling_metadata(metadata,1,fitting)
        bad=copy.deepcopy(metadata);bad['root_statistics']=[[2,99,2,4]]
        with self.assertRaisesRegex(ValueError,'outside training'):metrics.validate_sampling_metadata(bad,1,fitting)
        bad=copy.deepcopy(metadata);bad['resets_inside_loop']=1
        with self.assertRaises(ValueError):metrics.validate_sampling_metadata(bad,1,fitting)
        deterministic=copy.deepcopy(metadata);deterministic['root_statistics']*=2
        deterministic['rng']=[dict(torch_before='a',torch_after='a')]*2
        metrics.validate_sampling_metadata(deterministic,2,fitting)
        bad=copy.deepcopy(deterministic);bad['rng']=[dict(torch_before='a',torch_after='b'),dict(torch_before='a',torch_after='b')]
        with self.assertRaisesRegex(ValueError,'discontinuity'):metrics.validate_sampling_metadata(bad,2,fitting)

    def test_validation_test_routing_and_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);raw=[nx.path_graph(i+3) for i in range(6)]
            with (root/'raw_graphs.pickle').open('wb') as f:pickle.dump(raw,f)
            cache=dict(folder=str(root),source_ids=list(range(10,16)),split_source_ids={'train':[10,11,12]},
                       hashes={'raw_graphs.pickle':training.digest(root/'raw_graphs.pickle')},
                       manifest={'splits':{'train':[0,1,2],'dev':[3],'test':[4,5]},'identity':{'coarsening_alg':'SC0'}})
            _,ids,_,train_ids=metrics.route_reference(cache,'validation','development');self.assertEqual(ids,[13]);self.assertEqual(train_ids,[10,11,12])
            with self.assertRaises(ValueError):metrics.route_reference(cache,'test','development')
            self.assertEqual(metrics.route_reference(cache,'test','final')[1],[14,15])
            resolved={k:{} for k in ['model','gt','posenc_SignNet','posenc_RWSE','posenc_Cycles']}
            identity=dict(resolved_model=resolved,protocol={'evaluation':metrics.CONTRACT},source_cache=cache,
                          fitting={'source_ids':train_ids,'root_statistics':[[2,3,2,4],[2,4,3,6]]})
            training.atomic_json(root/'identity.json',identity)
            checkpoint=root/'checkpoint.pt';training.atomic_torch(checkpoint,{'identity_sha256':training.canonical_hash(identity)})
            artifact=root/'graphs.pickle.xz'
            with lzma.open(artifact,'wb') as f:pickle.dump([hierarchy(raw[3]),hierarchy(raw[3])],f)
            sampling=root/'sampling.json';training.atomic_json(sampling,dict(seed=123,resets_inside_loop=0,root_statistics=identity['fitting']['root_statistics'],rng=[{'torch_before':'a','torch_after':'b'},{'torch_before':'b','torch_after':'c'}]))
            provenance=root/'provenance.json';metrics.record_samples(root,checkpoint,artifact,sampling,provenance)
            context=dict(cache=cache,resolved=resolved,protocol={'evaluation':metrics.CONTRACT},identity=identity)
            result=metrics.evaluate_artifact(context,artifact,provenance,'validation','development',root/'eval')
            self.assertEqual(result['reference_source_ids'],[13]);self.assertEqual(result['metrics']['generated_count'],2)
            with self.assertRaises(ValueError):metrics.evaluate_artifact(context,artifact,provenance,'test','development',root/'forbidden')
            self.assertFalse((root/'forbidden').exists())
            artifact.write_bytes(artifact.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):metrics.evaluate_artifact(context,artifact,provenance,'validation','development',root/'tampered')


class ArchivedIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.context=training.resolve_protocol('configs/protocol/width64_ws0.yaml')

    def test_resolved_configuration_and_matched_contracts(self):
        a=training.resolve_protocol('configs/protocol/width64_imdb_a.yaml')
        b=training.resolve_protocol('configs/protocol/width64_imdb_b.yaml')
        self.assertTrue(training.assert_matched([a,b])['matched'])
        self.assertEqual(a['config'].gt.dim_hidden,64);self.assertEqual(a['config'].gt.attn_dropout,.5)
        self.assertIsNone(a['protocol']['training']['gradient_clip_norm'])
        mismatch=copy.deepcopy(b);mismatch['protocol']['evaluation']['bandwidth']=2.
        with self.assertRaises(ValueError):training.assert_matched([a,mismatch])
        mismatch=copy.deepcopy(b);mismatch['cache']['source_ids'][0]=-1
        with self.assertRaises(ValueError):training.assert_matched([a,mismatch])
        for file in ['width64_ws01','width64_ws1','width64_ba']:
            other=training.resolve_protocol('configs/protocol/'+file+'.yaml')
            self.assertTrue(training.assert_matched([self.context,other],same_cohort=False)['matched'])

    def test_archived_cache_is_authoritative_for_resolved_dataset(self):
        import yaml
        protocol=yaml.safe_load((training.ROOT/'configs/protocol/width64_imdb_b.yaml').read_text())
        protocol['base_config']='configs/imdb_binary/higen_imdb_seed51101.yaml'
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'protocol.yaml';path.write_text(yaml.safe_dump(protocol))
            context=training.resolve_protocol(path)
            self.assertEqual(context['resolved']['dataset']['coarsening_seed'],7001)
            self.assertEqual(context['resolved']['dataset']['cache_id'],'ef7be498dd55f128')

    def test_real_root_provenance_matches_generation_tuple_order(self):
        for context in [self.context,training.resolve_protocol('configs/protocol/width64_imdb_a.yaml')]:
            fitting=context['identity']['fitting'];manifest=context['cache']['manifest']
            self.assertEqual(fitting['root_tuple_order'],['levels','nodes','mass','directed_edges'])
            for position,row in zip(manifest['splits']['train'],fitting['root_statistics']):
                graph=manifest['graphs'][position]
                self.assertEqual(row,[2,graph['nodes'],graph['edges'],2*graph['edges']])
            meta=dict(seed=1,resets_inside_loop=0,root_statistics=fitting['root_statistics'][:1],
                      rng=[dict(torch_before='a',torch_after='b')])
            metrics.validate_sampling_metadata(meta,1,fitting)

    def test_width64_real_model_three_updates_resume(self):
        from utils.higen_data import HigenData
        c=self.context['config'];files=self.context['cache']['paths']
        opts=settings(max_updates=3,checkpoint_steps=[1,3],validation_every_updates=2,seed=1101)
        def run(path,resume=False,interrupt=None):
            model,initial=training.construct_model(self.context,resume)
            train=HigenData(c,files['train'][:4],4,tag='train');dev=HigenData(c,files['dev'][:2],2,tag='dev')
            with redirect_stdout(io.StringIO()):training.train_fixed(model,train,dev,opts,path,{'bounded_fixture':'four archived train sources; two dev sources'},resume=resume,initialization=initial,interrupt_after=interrupt)
            return initial
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            initial=run(a);run(b,interrupt=1);run(b,resume=True)
            x=training.trusted_load(Path(a)/'checkpoints/final.pt');y=training.trusted_load(Path(b)/'checkpoints/final.pt')
            for key in ['model','optimizer','scheduler','rng','sampler']:self.assertTrue(equal_state(x[key],y[key]),key)
            self.assertEqual(x['optimizer_step'],3);self.assertEqual(x['sampler']['epoch'],1);self.assertEqual(x['sampler']['cursor'],2)
            self.assertEqual(initial['constructor']['initialized_trainable_parameters'],1762029)
            self.assertGreater(initial['materialized_before_updates']['initialized_trainable_parameters'],1762029)
            report=training.ROOT/'reports/protocol-engineering/materialization-test.json'
            training.atomic_json(report,dict(test_only=True,optimizer_updates_per_execution=3,
                    optimizer_updates_in_this_test=6,initialization=initial,
                    final_parameters=x['parameters'],resume_model_optimizer_rng_sampler_bitwise_equal=True))

    def test_imdb_matched_materialization_across_hierarchy_variants(self):
        a=training.resolve_protocol('configs/protocol/width64_imdb_a.yaml')
        b=training.resolve_protocol('configs/protocol/width64_imdb_b.yaml')
        _,first=training.construct_model(a);_,second=training.construct_model(b)
        pa=first['materialized_before_updates'];pb=second['materialized_before_updates']
        self.assertEqual(pa,pb)
        self.assertEqual(first['constructor']['initialized_trainable_parameters'],1763629)
        training.atomic_json(training.ROOT/'reports/protocol-engineering/imdb-initialization-test.json',
                             dict(test_only=True,optimizer_updates=0,matched_initialization=pa,
                                  materialized_parameter_hash_identical=True,training_source_ids=first['calibration_source_ids']))

    def test_output_isolation(self):
        with self.assertRaises(ValueError):training.safe_run_directory('reports/extended-training/ws0/seed1101')
        with self.assertRaises(ValueError):training.safe_run_directory('exp/ws_multiseed/new')
        self.assertTrue(training.safe_run_directory('exp/protocol-engineering/example').is_relative_to(training.ROOT/'exp/protocol-engineering'))


if __name__=='__main__':
    # Recheck the existing audit's input hashes, not mutable new test outputs.
    manifest=training.ROOT/'reports/evaluation-audit/results-v2/integrity.json'
    guards=json.loads(manifest.read_text())['guarded_files'] if manifest.exists() else {}
    before={p:training.digest(training.ROOT/p) for p in guards}
    started=time.perf_counter();suite=unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    changed=[p for p,h in before.items() if training.digest(training.ROOT/p)!=h]
    summary=dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                 seconds=time.perf_counter()-started,historical_files_guarded=len(before),
                 historical_files_changed=changed,scientific_experiments_run=False,
                 real_higen_test_boundary='Six optimizer updates per suite execution, 4-source views; no generation and no 100-update smoke')
    report_dir=training.ROOT/'reports/protocol-engineering';report_dir.mkdir(parents=True,exist_ok=True)
    with (report_dir/'test-attempts.jsonl').open('a') as f:f.write(json.dumps(summary)+'\n')
    training.atomic_json(training.ROOT/'reports/protocol-engineering/test-results.json',summary)
    if changed:raise RuntimeError(f'Historical inputs changed: {changed}')
    raise SystemExit(0 if result.wasSuccessful() else 1)
