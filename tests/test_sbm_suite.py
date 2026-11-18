import copy
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch
from torch import nn

from utils.evaluate_metrics import evaluate
from utils.sbm_monitor import MMDReference, graph_features, isolated_evaluation
from utils.sbm_steps import GraphStream, apply_accumulated_update, checkpoint, restore
from utils.transform.posenc_stats import get_rw_landing_probs


class TinyGraphModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2,1)

    def forward(self, batch, return_components=False):
        graph = batch[0][0]
        loss = (self.linear(graph.x)-graph.y).square().mean()
        return loss, {'leaf_community_nll':loss.detach()}


def batch(x,y):
    return [(SimpleNamespace(x=x,y=y,bch_hg=torch.arange(len(x)),num_graphs=len(x)),None,None)]


class SuiteTests(unittest.TestCase):
    def test_edgeless_random_walk_encoding_is_floating_point(self):
        devices = ['cpu']+(['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                edges = torch.empty((2,0),dtype=torch.long,device=device)
                values = get_rw_landing_probs(list(range(1,9)),edges,num_nodes=3)
                self.assertTrue(values.is_floating_point())
                torch.testing.assert_close(values,torch.zeros((3,8),device=device))

    def test_accumulation_matches_one_mean_gradient_update(self):
        torch.manual_seed(7)
        x,y = torch.randn(20,2),torch.randn(20,1)
        model = TinyGraphModel()
        reference = copy.deepcopy(model)
        optimizer = torch.optim.SGD(model.parameters(),lr=.1,weight_decay=1e-4)
        expected_optimizer = torch.optim.SGD(reference.parameters(),lr=.1,weight_decay=1e-4)
        with patch('torch.cuda.is_available',return_value=False):
            loss,_,counts = apply_accumulated_update(model,optimizer,
                [batch(x[i:i+2],y[i:i+2]) for i in range(0,20,2)])
        expected,_ = reference(batch(x,y),return_components=True)
        expected.backward()
        expected_optimizer.step()
        for actual,wanted in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(actual,wanted)
        self.assertAlmostEqual(loss,float(expected.detach()),places=6)
        self.assertEqual(counts['source_graphs'],20)

    def test_evaluation_preserves_rng_modes_and_batchnorm(self):
        model = nn.Sequential(nn.BatchNorm1d(3),nn.Dropout(.5),nn.Linear(3,1))
        model.train()
        model[0].eval()
        modes = [module.training for module in model.modules()]
        parameters = {key:value.clone() for key,value in model.state_dict().items()}
        random.seed(1)
        np.random.seed(2)
        torch.manual_seed(3)
        py, np_state, pt = random.getstate(),np.random.get_state(),torch.get_rng_state()
        with patch('torch.cuda.is_available',return_value=False):
            with isolated_evaluation(model):
                self.assertFalse(model(torch.randn(4,3)).requires_grad)
                random.random()
                np.random.rand()
        self.assertEqual(random.getstate(),py)
        np.testing.assert_array_equal(np.random.get_state()[1],np_state[1])
        self.assertTrue(torch.equal(torch.get_rng_state(),pt))
        self.assertEqual([module.training for module in model.modules()],modes)
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,parameters[key])

    def test_checkpoint_restores_optimizer_stream_and_randomness(self):
        torch.manual_seed(11)
        np.random.seed(12)
        random.seed(13)
        model = TinyGraphModel()
        optimizer = torch.optim.Adam(model.parameters(),lr=.01)
        dataset = SimpleNamespace(np_rand=np.random.RandomState(14))
        stream = GraphStream(4,15)

        def update():
            loss,_ = model(batch(torch.randn(2,2),torch.randn(2,1)),True)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        update()
        stream.next(2)
        stream.next(2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'state.pth'
            with patch('torch.cuda.get_rng_state_all',return_value=[]), patch('torch.cuda.set_rng_state_all'):
                checkpoint(path,model,optimizer,{'optimizer_step':1},dataset,stream)
                expected = (random.random(),np.random.rand(),dataset.np_rand.rand(),stream.next(2))
                update()
                expected_weights = {key:value.clone() for key,value in model.state_dict().items()}
                state = restore(path,model,optimizer,dataset,stream)
                self.assertEqual(state['optimizer_step'],1)
                self.assertEqual((random.random(),np.random.rand(),dataset.np_rand.rand(),stream.next(2)),expected)
                update()
                for key,value in model.state_dict().items():
                    torch.testing.assert_close(value,expected_weights[key],rtol=0,atol=0)

    def test_cached_mmd_matches_production_evaluator(self):
        reference = [nx.path_graph(6),nx.cycle_graph(8),nx.complete_graph(5)]
        generated = [nx.cycle_graph(6),nx.path_graph(9)]
        bank = MMDReference(reference)
        actual,_ = bank.compare(graph_features(generated))
        expected = evaluate(reference,generated,list(actual))
        for key in actual:
            self.assertAlmostEqual(actual[key],expected[key],places=12)

    def test_bootstrap_shares_reference_resampling_between_sampling_seeds(self):
        bank = MMDReference([nx.path_graph(6),nx.cycle_graph(8),nx.complete_graph(5)])
        identical = graph_features([nx.cycle_graph(6),nx.cycle_graph(6)])
        _,first = bank.compare(identical,bootstrap=20,seed=1)
        _,second = bank.compare(identical,bootstrap=20,seed=2)
        for name in first:
            np.testing.assert_allclose(first[name],second[name],atol=1e-12)


if __name__ == '__main__':
    unittest.main()
