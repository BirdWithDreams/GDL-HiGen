"""Checks on the real loader and fixed-hierarchy augmentation stream."""
import copy
import glob
import pickle
import tempfile
import unittest
from pathlib import Path

import torch

from utils.arg_helper import get_config
from utils.higen_data import HigenData
from utils.within_community import augmentation_epoch_seed, permute_within_communities


class TrainingAugmentationTest(unittest.TestCase):
    def test_stream_validation(self):
        self.assertEqual(augmentation_epoch_seed(9101, 1), augmentation_epoch_seed(9101, 1))
        self.assertNotEqual(augmentation_epoch_seed(9101, 1), augmentation_epoch_seed(9101, 2))
        self.assertNotEqual(augmentation_epoch_seed(9101, 1), augmentation_epoch_seed(9102, 1))
        for seed, epoch in [(-1, 1), (True, 1), (2**32, 1), (1, 0)]:
            with self.assertRaises(ValueError):
                augmentation_epoch_seed(seed, epoch)

    def test_training_loader_uses_remapped_hierarchy(self):
        paths = sorted(glob.glob('data/confirmatory_split/enzyme/model_higen_train_BFSDC_precompute/*.p'))
        if not paths:
            self.skipTest('confirmatory ENZYMES cache unavailable')
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            config = get_config('configs/higen_Enz_confirmatory_bfsdc.yaml', exp_dir=temp, tag='test', gpu=-1)
            config.model.max_num_nodes = [125, 125]
            config.dataset.num_subgraph_batch = 100000
            config.dataset.within_community_augmentation_seed = 9101
            dataset = HigenData(config, paths[:1], 1, tag='train')
            with self.assertRaises(RuntimeError):
                dataset[0]
            original_bytes = Path(paths[0]).read_bytes()
            original = pickle.loads(original_bytes)[0]
            changed, mapping = permute_within_communities(original, augmentation_epoch_seed(9101, 1))
            _, repeated = permute_within_communities(original, augmentation_epoch_seed(9101, 1))
            _, next_epoch = permute_within_communities(original, augmentation_epoch_seed(9101, 2))
            self.assertTrue(torch.equal(mapping, repeated))
            self.assertFalse(torch.equal(mapping, next_epoch))
            self.assertTrue(torch.equal(original[-1].adj(True), changed[-1].adj(True)[mapping][:, mapping]))
            self.assertEqual(original.sum_leafedges, changed.sum_leafedges)
            self.assertEqual(original.num_leafedges, changed.num_leafedges)
            if original[-2] is not None:
                self.assertTrue(torch.equal(original[-2].adj(True), changed[-2].adj(True)))
                for index, part in enumerate(changed[-1].part_ls):
                    self.assertIs(changed[-2].child_part[index], part)
            explicit = Path(temp) / 'permuted.p'
            explicit.write_bytes(pickle.dumps([changed]))
            plain_config = copy.deepcopy(config)
            plain_config.dataset.within_community_augmentation_seed = None
            expected = HigenData(plain_config, [str(explicit)], 1, tag='train')[0]
            baseline = HigenData(plain_config, paths[:1], 1, tag='train')[0]
            dataset.set_epoch(1)
            actual = dataset[0]
            changed_labels = changed_features = False
            for actual_level, expected_level, base_level in zip(actual, expected, baseline):
                for actual_kind, expected_kind, base_kind in zip(actual_level[:2], expected_level[:2], base_level[:2]):
                    self.assertEqual(len(actual_kind), len(expected_kind))
                    self.assertEqual(len(actual_kind), len(base_kind))
                    for a, e, b in zip(actual_kind, expected_kind, base_kind):
                        for name in ('label', 'edge_index_aug', 'edge_index', 'edge_feat'):
                            torch.testing.assert_close(a[name], e[name], equal_nan=True)
                        changed_labels |= not torch.equal(a.label, b.label)
                        changed_features |= not torch.equal(a.edge_feat, b.edge_feat)
            self.assertTrue(changed_labels, 'the ordering must change a candidate label')
            self.assertTrue(changed_features, 'the ordering must reach model input features')
            self.assertEqual(Path(paths[0]).read_bytes(), original_bytes)
            # Evaluation tags do not apply training augmentation or require set_epoch.
            dev_item = HigenData(config, paths[:1], 1, tag='dev')[0]
            for a, b in zip(dev_item[-1][0], baseline[-1][0]):
                self.assertTrue(torch.equal(a.label, b.label))


if __name__ == '__main__':
    unittest.main()
