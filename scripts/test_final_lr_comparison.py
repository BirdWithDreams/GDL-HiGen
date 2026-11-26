"""Configuration and mocked command checks only: no models/optimizer steps/eval."""
import copy,json,tempfile,unittest,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import yaml
from scripts import final_lr_comparison as run
from scripts import analyze_final_lr as analysis


class ComparisonPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(run.t,'construct_model',side_effect=AssertionError('No model construction')):
            cls.contexts={name:run.resolve(f'configs/protocol/final_lr_{name}_1e-4.yaml') for name in ['ws0','imdb_a']}

    def test_matched_baselines_only_lr_and_provenance_differ(self):
        for name,c in self.contexts.items():
            baseline=run.phase_b.resolve(f'configs/protocol/phase_b_{name}.yaml')
            self.assertTrue(run.matched_to_baseline(c,baseline))
            self.assertEqual(c['protocol']['training']['max_updates'],15000)
            self.assertEqual(c['protocol']['training']['checkpoint_steps'],[5000,10000,15000])
            self.assertNotIn('continuation',c['protocol']);self.assertNotIn('phase_b',c['protocol'])
            self.assertFalse(c['protocol']['training']['early_stopping']);self.assertIsNone(c['protocol']['training']['gradient_clip_norm'])

    def test_changed_order_or_model_is_rejected(self):
        c=self.contexts['ws0'];baseline=run.phase_b.resolve('configs/protocol/phase_b_ws0.yaml')
        bad=copy.deepcopy(c);bad['protocol']['training']['order_seed']+=1
        with self.assertRaises(ValueError):run.matched_to_baseline(bad,baseline)
        bad=copy.deepcopy(c);bad['resolved']['model']['hidden_dim']=32
        with self.assertRaises(ValueError):run.matched_to_baseline(bad,baseline)

    def test_changed_baseline_pin_or_continuation_config_is_rejected(self):
        data=yaml.safe_load(Path('configs/protocol/final_lr_ws0_1e-4.yaml').read_text())
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'config.yaml';bad=copy.deepcopy(data);bad['lr_comparison']['baseline_identity_sha256']='invalid'
            file.write_text(yaml.safe_dump(bad))
            with self.assertRaises(ValueError):run.resolve(file)
            bad=copy.deepcopy(data);bad['continuation']={};file.write_text(yaml.safe_dump(bad))
            with self.assertRaises(ValueError):run.resolve(file)

    def test_constant_lr_schedule_and_state_restore_without_optimizer(self):
        fake=SimpleNamespace(param_groups=[{'lr':.0001}])
        first=run.phase_a.HorizonSchedule(fake,{'name':'constant','horizon_updates':30000},15000)
        self.assertEqual(first.apply(5000),.0001)
        second=run.phase_a.HorizonSchedule(SimpleNamespace(param_groups=[{'lr':.0001}]),{'name':'constant','horizon_updates':30000},15000)
        second.load_state_dict(first.state_dict());self.assertEqual(second.completed,5000)
        for step in [5001,10000,15000]:self.assertEqual(second.apply(step),.0001)
        self.assertEqual(second.stage_budget,15000)

    def test_train_command_starts_fresh_no_bootstrap(self):
        c=self.contexts['ws0']
        args=['final_lr_comparison','train','--config','unused','--run-dir','exp/protocol-engineering/final-lr-ws0-1e-4']
        with patch('sys.argv',args),patch.object(run,'resolve',return_value=c),patch.object(run.corrected,'train',return_value={'mocked_command_only':True}) as train,patch.object(run.phase_b,'bootstrap',side_effect=AssertionError('No bootstrap')):
            run.main();self.assertFalse(train.call_args.args[2])

    def test_generation_routing_never_inherits_old_5000_results(self):
        c=self.contexts['ws0']
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'identity.json').write_text(json.dumps(c['identity']))
            with patch('scripts.phase_b_records.record_cached_references'),patch('scripts.phase_b_records.record_existing',return_value={}),patch.object(run.phase_a,'generate',return_value={}) as generate,patch.object(run.phase_b,'inherited_evaluation',side_effect=AssertionError('Wrong LR baseline reuse')):
                run.generate(c,out,5000)
                self.assertEqual(generate.call_args.args[2:],(5000,60,601101))

    def test_saved_record_statistics_and_explicit_nonfinite(self):
        r=analysis.describe([1,2,3,4]);self.assertEqual(r['median'],2.5);self.assertAlmostEqual(r['p95'],3.85)
        self.assertTrue(analysis.describe([float('nan')])['statistics_unavailable'])
        self.assertEqual(analysis.compare_pair({'checkpoints':[]},{'checkpoints':[]}),[])

    def test_unmatched_saved_evaluation_reference_rejected(self):
        a={'step':5000,'evaluation_exists':True,'reference_source_ids':[1],'kernel':{},'sampling_seed':601101,'root_statistics':[]}
        b=copy.deepcopy(a);b['reference_source_ids']=[2]
        with self.assertRaises(ValueError):analysis.compare_pair({'checkpoints':[a]},{'checkpoints':[b]})

    def test_record_reader_hashes_and_underfilled_budget_fixture(self):
        # Serialization fixtures only: neither file contains a model or graph.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'run';directory=run/'generation-step-00015000';metrics=directory/'validation-evaluation/metrics.json'
            metrics.parent.mkdir(parents=True)
            (run/'identity.json').write_text(json.dumps({'resolved_model':{'model':{'max_num_nodes':[8,56]}}}))
            checkpoint=run/'checkpoint.pt';checkpoint.write_bytes(b'checkpoint fixture')
            generated=directory/'generated.pickle.xz';generated.write_bytes(b'graph artifact fixture')
            sampling=directory/'sampling.json';sampling.write_text(json.dumps({'seed':601101,'resets_inside_loop':0,'root_statistics':[[2,30,60,120]]}))
            digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
            p={}
            for kind,file in [('checkpoint',checkpoint),('generated',generated),('sampling_metadata',sampling)]:p.update({kind+'_path':str(file),kind+'_sha256':digest(file)})
            provenance=directory/'provenance.json';provenance.write_text(json.dumps(p))
            metrics.write_text(json.dumps({'sample_provenance':p,'sample_provenance_sha256':digest(provenance),'metrics':{'kernel':{},'per_graph':[]}}))
            (directory/'community-diagnostics.json').write_text(json.dumps({'communities':[{'nodes':56,'weighted_internal_mass':55,'parent_internal_budget':60,'error':None}]}))
            record={'checkpoints':[{'step':15000,'evaluation_exists':True,'metrics_path':str(metrics)}]}
            with patch.object(analysis,'ROOT',root):
                result=analysis.augment(run,copy.deepcopy(record))['checkpoints'][0]
                self.assertEqual(result['underfilled_communities'],1);self.assertEqual(result['unspent_internal_mass'],5)
                self.assertEqual(result['communities_at_cap'],1)
                generated.write_bytes(b'changed')
                with self.assertRaises(ValueError):analysis.augment(run,copy.deepcopy(record))

if __name__=='__main__':unittest.main(verbosity=2)
