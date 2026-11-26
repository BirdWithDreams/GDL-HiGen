"""Bounded config/checkpoint transport/record tests. Zero optimizer updates."""
import copy,json,pickle,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import networkx as nx
from scripts import development_phase_b as b
from scripts import phase_b_records as records
from scripts import compare_phase_b as comparison

class FixtureHierarchy(list):pass

class PhaseBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ws=b.resolve('configs/protocol/phase_b_ws0.yaml');cls.imdb=b.resolve('configs/protocol/phase_b_imdb_a.yaml')
        cls.source=b.source_state(cls.ws)

    def test_matched_configs_and_phase_limits(self):
        b.t.assert_matched([self.ws,self.imdb],same_cohort=False)
        for c in [self.ws,self.imdb]:
            self.assertEqual(c['protocol']['training']['max_updates'],15000)
            self.assertEqual(c['protocol']['training']['checkpoint_steps'],[5000,10000,15000])
            self.assertIsNone(c['protocol']['training']['gradient_clip_norm'])
        self.assertEqual(self.imdb['protocol']['training']['seed'],51101)
        self.assertNotIn('continuation',self.imdb['protocol'])

    def test_actual_checkpoint_transport_preserves_all_scientific_state(self):
        before=b.state_digest(self.source);new=b.stage_payload(self.source,self.ws['identity'])
        self.assertEqual(before,b.state_digest(self.source))
        for key in ['model','optimizer','rng','sampler','history','initialization','parameters']:
            self.assertEqual(b.state_digest(self.source[key]),b.state_digest(new[key]),key)
        self.assertEqual(new['optimizer_step'],5000);self.assertEqual(new['training']['max_updates'],15000)
        self.assertEqual(new['scheduler']['stage_budget'],15000);self.assertEqual(new['scheduler']['completed'],5000)
        opt=torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))],lr=.0005)
        scheduler=b.phase_a.HorizonSchedule(opt,new['training']['schedule'],15000)
        scheduler.load_state_dict(new['scheduler']);self.assertEqual(scheduler.apply(5001),.0005)
        old=b.t.BatchStream(84,2,2001101,self.source['sampler']);restored=b.t.BatchStream(84,2,2001101,new['sampler'])
        self.assertEqual(old.indices(),restored.indices());self.assertEqual(old.cursor,4)
        # Actual model/Adam restoration, but NO model forward or optimizer step.
        saved=b.t.rng_state()
        try:
            model,_=b.t.construct_model(self.ws,True);model.load_state_dict(new['model'])
            optimizer=torch.optim.Adam(model.parameters(),lr=.0005)
            optimizer.load_state_dict(new['optimizer'])
            self.assertEqual(b.t.parameter_inventory(model),new['parameters'])
            self.assertEqual(b.state_digest(optimizer.state_dict()),b.state_digest(new['optimizer']))
        finally:b.t.restore_rng(saved)

    def test_atomic_bootstrap_roundtrip_and_no_overwrite(self):
        original=b.t.path_from_root(self.ws['protocol']['continuation']['checkpoint']);before=b.t.digest(original)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'new-stage'
            with patch.object(b,'source_state',return_value=self.source):b.bootstrap(self.ws,out)
            state=b.t.trusted_load(out/'checkpoints/latest.pt')
            self.assertEqual(state['identity_sha256'],b.t.canonical_hash(self.ws['identity']))
            self.assertEqual(b.state_digest(state['optimizer']),b.state_digest(self.source['optimizer']))
            self.assertTrue((out/'checkpoints/step_00005000.pt').exists());self.assertTrue((out/'lineage.json').exists())
            self.assertFalse((out/'completion.json').exists())
            with self.assertRaises(FileExistsError):b.bootstrap(self.ws,out)
        self.assertEqual(before,b.t.digest(original))

    def test_source_hash_and_changed_scientific_settings_rejected(self):
        bad=copy.deepcopy(self.ws);bad['protocol']['continuation']['checkpoint_sha256']='invalid'
        with self.assertRaises(ValueError):b.source_state(bad)

    def test_inherited_evaluation_binding_without_generation_or_new_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'new-stage'
            with patch.object(b,'source_state',return_value=self.source):b.bootstrap(self.ws,out)
            def fixture_diagnostics(generated,output):
                Path(output).write_text(json.dumps({'summary':{'fixture_only':True}}))
            with patch.object(records,'record_existing',side_effect=fixture_diagnostics):
                result=b.inherited_evaluation(self.ws,out)
            self.assertTrue(result['reused'])
            read=comparison.read_run(out)
            self.assertTrue(read['checkpoints'][0]['inherited_evaluation'])
            self.assertEqual(read['checkpoints'][0]['generated_count'],60)
            self.assertEqual(read['new_stage_updates'],0)
            self.assertFalse((out/'generation-step-00005000').exists())
        bad=copy.deepcopy(self.ws);bad['identity']['resolved_model']['model']['hidden_dim']=32
        with self.assertRaises(ValueError):b.source_state(bad)

    def test_generation_scope_restores_phase_a(self):
        old=b.phase_a.STEPS
        with self.assertRaises(RuntimeError):
            with b.generation_steps():
                self.assertEqual(b.phase_a.STEPS,[5000,10000,15000]);raise RuntimeError('fixture')
        self.assertIs(b.phase_a.STEPS,old)

    def test_community_weight_and_size_records_keep_errors(self):
        coarse=nx.Graph();coarse.add_node(0,child_nodes=[0,1]);coarse.add_node(1,child_nodes=[2]);coarse.add_edge(0,0,edge_weight=2)
        leaf=nx.Graph();leaf.add_nodes_from([0,1,2]);leaf.add_edge(0,1,edge_weight=2)
        rows=records.community_records([coarse,leaf],0)
        self.assertEqual(rows[0]['nodes'],2);self.assertEqual(rows[0]['weighted_internal_mass'],2)
        self.assertEqual(rows[0]['binary_internal_edges'],1)
        self.assertEqual(records.distributions(rows)['community_size_frequencies'],{'1':1,'2':1})
        coarse.nodes[0].pop('child_nodes');bad=records.community_records([coarse,leaf],1)
        self.assertTrue(records.distributions(bad)['errors'])

    def test_reference_routing_reads_train_dev_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);hg=FixtureHierarchy([SimpleNamespace(part_ls=[SimpleNamespace(num_nodes=2),SimpleNamespace(num_nodes=1)])]);hg.num_leafnodes=3
            file=root/'cached.p'
            with file.open('wb') as f:pickle.dump([hg],f)
            cache=dict(hashes={'manifest.json':'fixture'},split_source_ids={'train':[11],'dev':[22],'test':[33]},paths={'train':[str(file)],'dev':[str(file)],'test':[str(root/'never-open-test.p')]})
            out=root/'references.json';records.record_cached_references({'cache':cache,'validation_cache':cache},out)
            r=json.loads(out.read_text());self.assertEqual(set(r['splits']),{'train','validation'})
            self.assertEqual(r['splits']['train']['graphs'][0]['source_id'],11)

    def test_saved_record_reader_handles_missing_and_rejects_test(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.assertEqual(comparison.read_run(root)['status'],'not_started')
            (root/'history.csv').write_text('optimizer_step,train_loss,validation_loss,learning_rate,gradient_norm_pre_clip\n5000,0.6,0.7,0.0005,0.1\n')
            dest=root/'generation-step-00005000/validation-evaluation';dest.mkdir(parents=True)
            (dest/'metrics.json').write_text(json.dumps(dict(stage='final',reference_split='test')))
            with self.assertRaises(ValueError):comparison.read_run(root)

if __name__=='__main__':unittest.main(verbosity=2)
