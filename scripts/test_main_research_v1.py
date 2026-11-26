"""Bounded orchestration tests. All scientific operations are mocked."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch,MagicMock
from contextlib import ExitStack
import torch
from scripts import main_research_v1 as main
from scripts import main_calibration_v1 as calibration
from scripts import analyze_main_v1 as analysis


class FakeHierarchy(list):
    def __init__(self,value):super().__init__([]);self.value=value
    def to_networkx(self,**kwargs):return ['unmodified-mock-output',self.value,'incomplete-retained']


class MainTests(unittest.TestCase):
    def test_matrix_contract_and_matching_seeds(self):
        jobs=main.matrix()['jobs'];self.assertEqual(len(jobs),18)
        self.assertEqual(len({j['run_dir'] for j in jobs}),18)
        import yaml
        for j in jobs:
            p=yaml.safe_load((main.ROOT/j['config']).read_text());main.contract({'protocol':p},j)
            changed=copy.deepcopy(p);changed['training']['lr']=.0005
            with self.assertRaises(ValueError):main.contract({'protocol':changed},j)
        for a in [j for j in jobs if j['condition']=='imdb-a']:
            b=next(j for j in jobs if j['condition']=='imdb-b' and j['training_seed']==a['training_seed'])
            self.assertEqual(a['sampling_seed'],b['sampling_seed'])

    def test_real_real_disjoint_counts(self):
        for count in [12,24]:
            a,b=calibration.disjoint_draw(list(range(84)),count,91001)
            self.assertEqual((len(a),len(b)),(count,60));self.assertFalse(set(a)&set(b))
            self.assertEqual((a,b),calibration.disjoint_draw(list(range(84)),count,91001))
        with self.assertRaises(ValueError):calibration.disjoint_draw(list(range(83)),24,1)

    def test_no_partial_seed_averages(self):
        self.assertEqual(analysis.summary([1,2,3]),dict(n=3,expected=3,mean=2,sample_sd=1))
        self.assertIsNone(analysis.summary([1,2,None])['mean'])
        self.assertEqual(analysis.summary([1,float('nan'),2])['n'],2)

    def test_resume_fresh_interrupted_complete_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(main,'run_path',return_value=Path(tmp)/'run'),patch.object(main.corrected,'train',return_value={'optimizer_step':15000}) as engine:
            out=Path(tmp)/'run';c={'identity':{'test':True}};j={}
            main.train(j,c,True);self.assertFalse(engine.call_args.kwargs['resume'])
            (out/'checkpoints').mkdir(parents=True);main.t.atomic_json(out/'identity.json',c['identity'])
            main.t.atomic_torch(out/'checkpoints/latest.pt',dict(identity_sha256=main.t.canonical_hash(c['identity']),optimizer_step=250))
            with self.assertRaises(FileExistsError):main.train(j,c,False)
            main.train(j,c,True);self.assertTrue(engine.call_args.kwargs['resume'])
            main.t.atomic_torch(out/'checkpoints/latest.pt',dict(identity_sha256=main.t.canonical_hash(c['identity']),optimizer_step=15000))
            for f in ['step_00015000.pt','final.pt']:(out/'checkpoints'/f).write_text('existing')
            main.t.atomic_json(out/'completion.json',{'optimizer_step':15000})
            before=engine.call_count;self.assertEqual(main.train(j,c,True)['reason'],'already_complete');self.assertEqual(engine.call_count,before)
            (out/'failures.jsonl').write_text('failure\n')
            with self.assertRaises(RuntimeError):main.train(j,c,True)

    def test_test_secondary_guard(self):
        # Guard executes before any artifact access or evaluation.
        with patch('scripts.protocol_metrics.evaluate_artifact') as evaluate:
            with self.assertRaises(ValueError):main.evaluate({}, {},5000,'test')
            evaluate.assert_not_called()

    def test_calibration_train_only_and_reuses_baselines(self):
        from scripts import protocol_metrics as metrics
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);ids=list(range(84));c={'cache':{'hashes':{'raw_graphs.pickle':'original'}}}
            stack.enter_context(patch.object(main.t,'ROOT',root));stack.enter_context(patch.object(main,'resolve',return_value=c))
            def route(cache,split,stage):
                self.assertEqual(stage,'development' if split=='validation' else 'final')
                n=12 if split=='validation' else 24
                return ['heldout']*n,list(range(100,100+n)),['train']*84,ids
            stack.enter_context(patch.object(metrics,'route_reference',side_effect=route))
            def baseline(graphs,source_ids,seed,count,**kwargs):
                self.assertEqual(graphs,['train']*84);self.assertEqual(source_ids,ids);self.assertEqual(count,60)
                return {'er_train_joint':['mock']*60,'degree_switch_train':['mock']*60},{'fit_source_ids':source_ids}
            fit=stack.enter_context(patch.object(metrics,'random_baselines',side_effect=baseline))
            evaluate=stack.enter_context(patch.object(metrics,'evaluate_graphs',return_value={'mock_metrics':True}))
            calibration.run('ws0','validation',True);self.assertEqual(fit.call_count,3)
            calibration.run('ws0','test',True);self.assertEqual(fit.call_count,3)
            # Nine comparisons per split: six simple-generator and three real-real.
            self.assertEqual(evaluate.call_count,18)
            calibration.run('ws0','test',True);self.assertEqual(evaluate.call_count,18)

    def test_paired_summary_saved_records(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(analysis,'ROOT',Path(tmp)):
            root=Path(tmp);(root/'configs/main_v1').mkdir(parents=True)
            jobs=[j for j in main.matrix()['jobs'] if j['condition'].startswith('imdb')]
            (root/'configs/main_v1/matrix.json').write_text(json.dumps({'jobs':jobs}))
            for job in jobs:
                d=root/job['run_dir']/'generation-step-00015000/test-final-evaluation';d.mkdir(parents=True)
                value=job['training_seed']/100000.+(.2 if job['condition']=='imdb-b' else 0)
                (d/'metrics.json').write_text(json.dumps(dict(reference_split='test',stage='final',reference_source_ids=[101],metrics={'psd_mmd2_clustering':value})))
            result=analysis.collect();rows=[r for r in result['paired_summary'] if r['split']=='test' and r['metric']=='psd_mmd2_clustering']
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['n'],3);self.assertAlmostEqual(rows[0]['mean'],.2);self.assertAlmostEqual(rows[0]['sample_sd'],0)

    def test_generation_journal_resume_no_resampling(self):
        from scripts import protocol_bn_calibration as bn,protocol_metrics as metrics,phase_b_records as records
        from utils.graph_helper import HG
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);identity={'test':'mock'};c={'identity':identity,'cache':{'paths':{'train':[]},'split_source_ids':{'train':[1]}},'pmf':MagicMock()}
            c['pmf'].sample2.return_value=[[2,30,60,120]]*60;j={'sampling_seed':551101}
            fake=MagicMock();calls=[0];interrupt=[True]
            def draw(_):
                if interrupt[0] and calls[0]==3:raise KeyboardInterrupt()
                calls[0]+=1;return [FakeHierarchy(float(torch.rand(())))]
            fake.generate.side_effect=draw
            for obj,name,value in [(main,'run_path',lambda _:root),(main.t,'construct_model',lambda *_:(fake,{})),(main.t,'datasets',lambda _:([],[])),(main.t,'parameter_inventory',lambda _:dict(count=5)),(main.corrected,'bn_hash',lambda _:'fixed'),(bn,'calibrated_copy',lambda *_:(fake,{})),(bn,'select_parent_gps',lambda *_:False),(HG,'make_root_graph',lambda **_:MagicMock()),(records,'record_cached_references',lambda *_:None)]:stack.enter_context(patch.object(obj,name,value))
            def record(*args):main.t.atomic_json(args[-1],{'mock':True})
            stack.enter_context(patch.object(metrics,'record_samples',side_effect=record));stack.enter_context(patch.object(records,'record_existing',side_effect=record))
            main.t.atomic_json(root/'identity.json',identity);(root/'checkpoints').mkdir()
            main.t.atomic_torch(root/'checkpoints/step_00005000.pt',dict(model={},optimizer_step=5000,identity_sha256=main.t.canonical_hash(identity)))
            global_rng=torch.get_rng_state().clone()
            with self.assertRaises(KeyboardInterrupt):main.generate(j,c,5000)
            self.assertTrue(torch.equal(global_rng,torch.get_rng_state()))
            dest=root/'generation-step-00005000';self.assertEqual(len(list(dest.glob('sample-*.pt'))),3)
            first=[main.t.digest(dest/f'sample-{i:03d}.pt') for i in range(3)]
            interrupt[0]=False;main.generate(j,c,5000,True)
            self.assertEqual(calls[0],60);self.assertEqual(c['pmf'].sample2.call_count,1)
            self.assertEqual(first,[main.t.digest(dest/f'sample-{i:03d}.pt') for i in range(3)])
            graphs=metrics.load_graphs(dest/'generated.pickle.xz');self.assertEqual(len(graphs),60);self.assertTrue(all(g[-1]=='incomplete-retained' for g in graphs))
            sampling=json.loads((dest/'sampling.json').read_text());self.assertEqual(sampling['resets_inside_loop'],0)
            self.assertTrue(all(a['torch_after']==b['torch_before'] for a,b in zip(sampling['rng'],sampling['rng'][1:])))
            torch.manual_seed(j['sampling_seed']);expected=[float(torch.rand(())) for _ in range(60)]
            self.assertEqual([g[1] for g in graphs],expected);torch.set_rng_state(global_rng)
            self.assertEqual(main.generate(j,c,5000,True)['reason'],'already_generated')

    def test_shell_failure_and_resume_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'scripts').mkdir();shutil.copy(main.ROOT/'scripts/run_main_v1.sh',root/'scripts/run_main_v1.sh')
            fake=root/'fake-python';fake.write_text('#!/bin/bash\necho "$*" >> calls.txt\ncase "$*" in *" jobs") printf "one\\ntwo\\nthree\\n";; *"--job two"*) exit 7;; esac\n');fake.chmod(0o755)
            import os
            env=dict(os.environ,HIGEN_PYTHON=str(fake))
            result=subprocess.run(['bash',str(root/'scripts/run_main_v1.sh'),'train','--resume'],env=env,capture_output=True)
            self.assertEqual(result.returncode,7);calls=(root/'calls.txt').read_text();self.assertIn('--resume',calls);self.assertNotIn('--job three',calls)
            result=subprocess.run(['bash',str(root/'scripts/run_main_v1.sh'),'train','--resume','--continue-on-error'],env=env,capture_output=True)
            self.assertEqual(result.returncode,1);self.assertIn('--job three',(root/'calls.txt').read_text())


if __name__=='__main__':unittest.main(verbosity=2)
