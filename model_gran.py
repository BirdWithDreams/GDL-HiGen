"""Unified runner for the 7-layer GRAN baseline used in RQ4 ordering studies."""
import json
import os
from pathlib import Path
import random
import time

import networkx as nx
import numpy as np
import torch

from utils.evaluation import TVMMDReference, compute_diversity, select_checkpoint
from utils.gran.gran_data import GRANData
from utils.gran.gran_model import GRANMixtureBernoulli
from utils.logger import get_logger
from utils.ordering import (
    ensure_ordered_cache,
    ensure_topology_grouped_enzyme_split,
    extract_ordered_adjacencies,
)
from utils.train_helper import load_model

logger = get_logger('exp_logger')


class SuppliedOrderGRANData(GRANData):
    """Keep the exact supplied node ordering instead of re-sorting graphs."""

    def _get_graph_data(self, adjacency):
        return [adjacency]


class GRANRunner:
    """Train, sample, and evaluate 7-layer GRAN on matched HiGen ENZYMES orderings."""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)
        self.save_dir = Path(config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        ds = config.dataset
        base_path = ds.data_path
        if ds.get('split_mode') == 'topology_grouped' and ds.name == 'enzyme':
            ensure_topology_grouped_enzyme_split(
                base_path,
                seed=ds.get('split_seed', 1234),
                node_order=ds.get('source_node_order', 'BFSDC'),
            )
        resolved_path = ensure_ordered_cache(
            base_path,
            ds.name,
            ds.get('ordering_mode', 'none'),
            ds.get('ordering_seed', 5678),
            node_order=ds.get('source_node_order', 'BFSDC'),
        )
        self.splits = extract_ordered_adjacencies(
            resolved_path,
            ds.name,
            node_order=ds.get('source_node_order', 'BFSDC'),
        )
        self.train_adjs = self.splits['train']['adjs']
        self.train_graphs = self.splits['train']['graphs']
        self.dev_graphs = self.splits['dev']['graphs']
        self.test_graphs = self.splits['test']['graphs']
        self.config.model.max_num_nodes = max(len(a) for a in self.train_adjs)
        self.config.dataset.data_path = str(self.save_dir)
        logger.info(
            f'GRAN loaded {ds.name} ({ds.get("ordering_mode", "canonical")}): '
            f'train/val/test = {len(self.train_adjs)}/{len(self.dev_graphs)}/{len(self.test_graphs)}'
        )

    def _build_model(self):
        return GRANMixtureBernoulli(self.config).to(self.device)

    def _move_batch(self, batch):
        moved = {}
        for k, v in batch.items():
            moved[k] = v.to(self.device) if torch.is_tensor(v) else v
        return moved

    def train(self, tracking=None):
        dataset = SuppliedOrderGRANData(self.config, self.train_adjs)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.train.batch_size,
            shuffle=self.config.train.get('shuffle', True),
            collate_fn=dataset.collate_fn,
            num_workers=self.config.train.get('num_workers', 0),
        )
        model = self._build_model()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.train.lr,
            weight_decay=self.config.train.get('wd', 0.0),
        )
        max_epoch = int(self.config.train.max_epoch)
        snapshot_epoch = int(self.config.train.get('snapshot_epoch', 200))

        for epoch in range(1, max_epoch + 1):
            t0 = time.monotonic()
            model.train()
            total_loss, seen = 0.0, 0
            for (batch,) in loader:
                batch = self._move_batch(batch)
                optimizer.zero_grad(set_to_none=True)
                loss = model(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite GRAN loss at epoch {epoch}')
                loss.backward()
                optimizer.step()
                n = len(batch['num_nodes_gt'])
                total_loss += float(loss.detach()) * n
                seen += n
            mean_loss = total_loss / max(seen, 1)
            elapsed = time.monotonic() - t0
            if epoch == 1 or epoch % self.config.train.get('display_iter', 10) == 0 or epoch == max_epoch:
                logger.info(f'GRAN epoch {epoch:04d}/{max_epoch:04d} loss={mean_loss:.6f} ({elapsed:.2f}s)')
            if tracking is not None:
                tracking.log({'epoch': epoch, 'train/nll': mean_loss, 'train/epoch_seconds': elapsed})
            if epoch % snapshot_epoch == 0 or epoch == max_epoch:
                ckpt_path = self.save_dir / f'model_snapshot_{epoch:07d}.pth'
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': epoch}, ckpt_path)

    def generate_graphs(self, checkpoint_path, num_graphs, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = self._build_model()
        load_model(model, str(checkpoint_path), str(self.device))
        model.eval()
        pmf = np.bincount([len(a) for a in self.train_adjs])[1:].astype(np.float64)
        pmf /= pmf.sum()
        graphs = []
        with torch.inference_mode():
            for _ in range(num_graphs):
                adj, = model({'is_sampling': True, 'batch_size': 1, 'num_nodes_pmf': pmf})
                graphs.append(nx.from_numpy_array(adj.detach().cpu().numpy()))
        return graphs

    def evaluate(self, checkpoint_override=None, tracking=None):
        eval_cfg = self.config.get('eval', None)
        if not eval_cfg:
            return None
        metrics = list(eval_cfg.get('metrics', ['degree', 'clustering', '4orbits', 'spectral']))
        scale = float(eval_cfg.get('scale', 1.0))
        seeds = list(eval_cfg.get('sampling_seeds', [1234, 1235, 1236]))
        num_gen = int(eval_cfg.get('num_gen', len(self.dev_graphs)))
        selection_rule = eval_cfg.get('selection', 'mean_mmd')

        if checkpoint_override:
            ckpt = Path(checkpoint_override)
            if not ckpt.is_file():
                ckpt = self.save_dir / f'model_snapshot_{int(checkpoint_override):07d}.pth'
            candidates = [(ckpt.stem, ckpt)]
        else:
            epochs = list(eval_cfg.get('candidate_epochs', [self.config.train.max_epoch]))
            candidates = [
                (ep, self.save_dir / f'model_snapshot_{int(ep):07d}.pth')
                for ep in epochs
                if (self.save_dir / f'model_snapshot_{int(ep):07d}.pth').is_file()
            ]
        if not candidates:
            raise FileNotFoundError(f'No GRAN checkpoints found in {self.save_dir}')

        dev_ref = TVMMDReference(self.dev_graphs, metrics=metrics)
        test_ref = TVMMDReference(self.test_graphs, metrics=metrics)
        history = []
        gen_cache = {}
        for label, ckpt in candidates:
            val_rows = []
            gen_sets = {}
            for s in seeds:
                graphs = self.generate_graphs(ckpt, num_gen, int(s))
                gen_sets[int(s)] = graphs
                val_rows.append(dev_ref.score(graphs, scale=scale))
            val_mean = {m: float(np.mean([r[m] for r in val_rows])) for m in metrics}
            history.append({'step': label, 'checkpoint': str(ckpt), 'validation': val_mean})
            gen_cache[str(ckpt)] = gen_sets

        selected = select_checkpoint(history, rule=selection_rule, metrics=metrics)
        final = history[-1]
        summary = {'model': 'GRANMixtureBernoulli', 'selection_rule': selection_rule, 'candidates': history}
        for name, entry in (('selected', selected), ('final', final)):
            test_rows = [test_ref.score(g, scale=scale) for g in gen_cache[entry['checkpoint']].values()]
            all_gen = [g for graphs in gen_cache[entry['checkpoint']].values() for g in graphs]
            disconnected = float(np.mean([not nx.is_connected(g) for g in all_gen if len(g) > 0]))
            summary[name] = {
                'step': entry['step'],
                'checkpoint': entry['checkpoint'],
                'validation': entry['validation'],
                'test_mean': {m: float(np.mean([r[m] for r in test_rows])) for m in metrics},
                'test_std': {m: float(np.std([r[m] for r in test_rows], ddof=1)) if len(test_rows) > 1 else 0.0 for m in metrics},
                'disconnected_fraction': disconnected,
            }
            if eval_cfg.get('compute_diversity', False):
                summary[name]['diversity'] = compute_diversity(
                    next(iter(gen_cache[entry['checkpoint']].values())),
                    train_graphs=self.train_graphs,
                )

        out_path = self.save_dir / 'evaluation_summary.json'
        out_path.write_text(json.dumps(summary, indent=2) + '\n')
        logger.info(f'GRAN evaluation saved to {out_path}')
        if tracking is not None:
            for tag_name in ('selected', 'final'):
                tracking.summary.update({
                    f'{tag_name}/test_{m}': v for m, v in summary[tag_name]['test_mean'].items()
                })
        return summary
