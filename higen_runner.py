from __future__ import (division, print_function)
from collections import defaultdict
import json
import lzma
import math
import os
from pathlib import Path
import pickle
import random
import time

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from tqdm import tqdm

from model_higen import *
from utils.bn_calibration import calibrated_copy
from utils.dataset.dataset_preprocessing import get_multilevel_graph_dataset
from utils.dataset.synthetic_cache import SYNTHETIC_GENERATORS, prepare_cache
from utils.dataset.watts_strogatz import split_indices
from utils.evaluation import (
    TVMMDReference,
    compute_diversity,
    random_baselines,
    real_vs_real_reference,
    score_emd_mmd,
    score_psd_protocol,
    select_checkpoint,
)
from utils.graph_helper import *
from utils.higen_data import *
from utils.logger import get_logger
from utils.ordering import (
    ensure_disjoint_split_from_archive,
    ensure_extracted_benchmark,
    ensure_ordered_cache,
    ensure_topology_grouped_enzyme_split,
)
from utils.train_helper import load_model, snapshot
from utils.vis_helper import draw_HG_list_separate

logger = get_logger('exp_logger')


class _GraphStream:
    """Deterministic cycling permutation of training graphs for step-based training."""

    def __init__(self, count, seed):
        self.rng = np.random.RandomState(int(seed))
        self.order = self.rng.permutation(count).tolist()
        self.cursor = 0

    def next(self, size):
        selected = []
        while len(selected) < size:
            if self.cursor >= len(self.order):
                self.order = self.rng.permutation(len(self.order)).tolist()
                self.cursor = 0
            take = min(size - len(selected), len(self.order) - self.cursor)
            selected.extend(self.order[self.cursor:self.cursor + take])
            self.cursor += take
        return selected


class HiGeN_Runner(object):

    def __init__(self, config):
        if config.dataset.get('generator') in SYNTHETIC_GENERATORS:
            prepare_cache(config)
        config.logger = logger
        self.config = config
        config.model.temperature = 1
        self.dataset_conf = config.dataset
        self.model_conf = config.model
        self.train_conf = config.train
        self.test_conf = config.test
        self.use_gpu = config.use_gpu
        self.gpus = config.gpus
        self.device = config.device
        self.use_amp = config.use_amp
        self.writer = SummaryWriter(config.save_dir)
        self.is_vis = config.test.is_vis
        self.better_vis = config.test.better_vis
        self.num_vis = config.test.num_vis
        self.vis_num_row = config.test.vis_num_row
        self.is_single_plot = config.test.is_single_plot
        self.num_gpus = len(self.gpus)
        self.is_shuffle = config.dataset.get('shuffle_before_split', False)
        self.verbose = config.get('verbose', 1)

        self.train_ratio = config.dataset.train_ratio
        self.dev_ratio = config.dataset.dev_ratio
        self.num_levels = config.dataset.num_levels
        self.model_conf.num_levels = config.dataset.num_levels
        self.seed = config.seed
        self.num_canonical_order = config.model.num_canonical_order

        if self.train_conf.get('is_resume', False):
            self.config.save_dir = self.train_conf.resume_dir

        self._prepare_and_load_splits()

        logger.info(f'Train/val/test = {self.num_train}/{self.num_dev}/{self.num_test_gt}')

        def compute_edge_ratio(G_list):
            num_edges_max, num_edges = [0.0] * self.num_levels, [0.0] * self.num_levels
            for GG in G_list:
                for l in range(self.num_levels):
                    if GG[0][l] is None:
                        continue
                    num_pts = GG[0][l].num_nodes
                    num_edges_max[l] += num_pts * (num_pts - 1) / 2
                    num_edges[l] += GG[0][l].num_edges / 2
            return [(num_edges_max[l] - num_edges[l]) / max(num_edges[l], 1.0) for l in range(self.num_levels)]

        self.config.dataset.sparse_ratio = compute_edge_ratio(self.graphs_train)
        for l in range(self.num_levels):
            logger.info(f'LEVEL {l}, No Edges vs. Edges in training set = {self.config.dataset.sparse_ratio[l]}')

        self.stat_HG_pmf = PMF_stat_HG(self.graphs_train)
        self.config.model.max_num_nodes = self.stat_HG_pmf.max_num_nodes
        self.config.model.stat_HG_pmf = self.stat_HG_pmf

    def _split_cache_exists(self):
        base = Path(self.config.dataset.data_path) / self.config.dataset.name
        return all(
            (base / f'{self.config.model.name}_{split}_{self.config.dataset.node_order}_precompute').is_dir()
            for split in ('train', 'dev', 'test')
        )

    def _prepare_and_load_splits(self):
        config = self.config
        ds = self.dataset_conf
        split_mode = ds.get('split_mode', None)
        is_synthetic = ds.get('generator') in SYNTHETIC_GENERATORS

        # Handle archive-backed clean splits (RQ1/RQ4) before loading caches.
        if split_mode == 'topology_grouped' and ds.name == 'enzyme':
            ensure_topology_grouped_enzyme_split(
                ds.data_path,
                seed=ds.get('split_seed', 1234),
                node_order=ds.node_order,
                model_name=config.model.name,
            )
        elif split_mode == 'holdout_val_archive':
            ensure_disjoint_split_from_archive(
                ds.data_path,
                ds.name,
                seed=ds.get('split_seed', 1234),
                train_ratio=self.train_ratio,
                dev_ratio=self.dev_ratio,
                node_order=ds.node_order,
                model_name=config.model.name,
            )
        elif not is_synthetic and not ds.is_overwrite_precompute:
            if Path(ds.data_path).resolve() == Path('data').resolve():
                ensure_extracted_benchmark(ds.name, ds.data_path)

        # Apply fixed-hierarchy node ordering permutation if requested (RQ4).
        if ds.get('ordering_mode') and ds.ordering_mode not in ('none', 'canonical', 'bfsdc'):
            ds.data_path = ensure_ordered_cache(
                ds.data_path,
                ds.name,
                ds.ordering_mode,
                ds.get('ordering_seed', 5678),
                node_order=ds.node_order,
                model_name=config.model.name,
            )

        need_precompute = (
            ds.is_overwrite_precompute
            or is_synthetic
            or (ds.get('auto_prepare', False) and not self._split_cache_exists())
        )

        if need_precompute:
            _graphs0 = get_multilevel_graph_dataset(
                config.dataset.name,
                node_orders=self.dataset_conf.node_order,
                data_dir=self.dataset_conf.data_path,
                max_num_level=self.dataset_conf.num_levels,
                is_overwrite_precompute=True,
                level_startFromRoot=config.dataset.level_startFromRoot,
                load_afew=config.dataset.get('load_afew', np.inf),
                coarsening_alg=config.dataset.get('coarsening_alg', 'Louvain'),
                louvain_seed=config.dataset.get('louvain_seed', config.seed),
                dataset_config=config.dataset,
            )

            _graphs = []
            for i_g, _graph in enumerate(_graphs0):
                if _graph[0][0] is None:
                    if is_synthetic:
                        raise ValueError(f'Incomplete synthetic hierarchy for sample {i_g}')
                    logger.info(f'Removing incomplete graph: {_graph[0][-1].get("graph_name", i_g)}')
                    continue
                _graphs.append(_graph)

            self.num_graphs = len(_graphs)
            self.num_train = int(float(self.num_graphs) * self.train_ratio)
            self.num_dev = int(float(self.num_graphs) * self.dev_ratio)
            self.num_test_gen = config.test.num_test_gen

            effective_mode = split_mode
            if effective_mode is None:
                if is_synthetic:
                    effective_mode = 'disjoint_ratios'
                elif self.dataset_conf.get('holdout_validation', False):
                    effective_mode = 'holdout_val'
                else:
                    effective_mode = 'released'

            if effective_mode == 'disjoint_ratios':
                splits = split_indices(
                    self.num_graphs,
                    self.train_ratio,
                    self.dev_ratio,
                    ds.get('split_seed', self.seed),
                    ds.get('split_shuffle', True),
                )
                self.graphs_train = [_graphs[i] for i in splits['train']]
                self.graphs_dev = [_graphs[i] for i in splits['dev']]
                self.graphs_test = [_graphs[i] for i in splits['test']]
            else:
                if self.is_shuffle:
                    npr = np.random.RandomState(ds.get('split_seed', self.seed))
                    npr.shuffle(_graphs)
                train_pool_size = self.num_train
                if effective_mode == 'holdout_val':
                    if self.num_dev >= train_pool_size:
                        raise ValueError('Validation size must be smaller than the training pool')
                    self.graphs_dev = _graphs[:self.num_dev]
                    self.graphs_train = _graphs[self.num_dev:train_pool_size]
                else:
                    self.graphs_train = _graphs[:self.num_train]
                    self.graphs_dev = _graphs[:self.num_dev]
                self.graphs_test = _graphs[train_pool_size:]

            self.num_train = len(self.graphs_train)
            self.num_dev = len(self.graphs_dev)
            self.num_test_gt = len(self.graphs_test)

            self.file_names_train, _ = save_load_graphs(self.graphs_train, 'train', config=config)
            self.file_names_dev, _ = save_load_graphs(self.graphs_dev, 'dev', config=config)
            self.file_names_test, _ = save_load_graphs(self.graphs_test, 'test', config=config)
        else:
            self.file_names_train, self.graphs_train = save_load_graphs(None, 'train', config=config, to_load=True)
            self.file_names_dev, self.graphs_dev = save_load_graphs(None, 'dev', config=config, to_load=True)
            self.file_names_test, self.graphs_test = save_load_graphs(None, 'test', config=config, to_load=True)

            self.num_train = len(self.graphs_train)
            self.num_dev = len(self.graphs_dev)
            self.num_test_gt = len(self.graphs_test)
            self.num_graphs = self.num_test_gt + self.num_train + (
                self.num_dev if (split_mode == 'disjoint_ratios' or is_synthetic) else 0
            )
            self.num_test_gen = config.test.num_test_gen

    def _build_optimizer(self, model):
        params = list(filter(lambda p: p.requires_grad, model.parameters()))
        if self.train_conf.optimizer == 'SGD':
            return optim.SGD(
                params,
                lr=self.train_conf.lr,
                momentum=self.train_conf.get('momentum', 0.9),
                weight_decay=self.train_conf.wd,
            )
        if self.train_conf.optimizer == 'Adam':
            return optim.Adam(params, lr=self.train_conf.lr, weight_decay=self.train_conf.wd)
        raise ValueError(f'Unsupported optimizer: {self.train_conf.optimizer}')

    def _make_amp(self):
        dev_type = torch.device(self.device).type
        if dev_type == 'cuda':
            amp = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.use_amp)
        elif dev_type == 'mps':
            if self.use_amp:
                raise ValueError('AMP is not supported on MPS; omit --amp.')
            amp = torch.autocast(device_type='mps', enabled=False)
        else:
            amp = torch.autocast(device_type='cpu', dtype=torch.bfloat16, enabled=self.use_amp)
        scaler = torch.cuda.amp.GradScaler(
            init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5,
            growth_interval=2000, enabled=self.use_amp and dev_type == 'cuda',
        )
        return amp, scaler

    def _check_finite_grads(self, model, label):
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f'Non-finite gradient for {name} at {label}')

    def train(self, tracking=None):
        mode = self.train_conf.get('mode', 'epoch')
        if mode == 'steps':
            return self._train_steps(tracking=tracking)
        return self._train_epochs(tracking=tracking)

    def _train_epochs(self, tracking=None):
        train_dataset = HigenData(
            self.config, self.file_names_train, self.num_train, tag='train'
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.train_conf.batch_size,
            shuffle=self.train_conf.shuffle,
            num_workers=self.train_conf.num_workers,
            collate_fn=train_dataset.collate_fn,
            drop_last=False,
        )

        model = Graph_Gen_MultiLevels(self.config).to(self.device)
        optimizer = self._build_optimizer(model)
        lr_scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=self.train_conf.lr_decay_epoch, gamma=self.train_conf.lr_decay
        )
        amp, scaler = self._make_amp()

        resume_epoch = 0
        if self.train_conf.get('is_resume', False):
            model_file = os.path.join(self.train_conf.resume_dir, self.train_conf.resume_model)
            load_model(model, model_file, self.device, optimizer=optimizer, scheduler=lr_scheduler)
            resume_epoch = self.train_conf.resume_epoch

        iter_count = 0
        results = defaultdict(list)
        dev_type = torch.device(self.device).type
        for epoch in range(resume_epoch, self.train_conf.max_epoch):
            epoch_start = time.monotonic()
            model.train()
            train_dataset.set_epoch(epoch + 1)
            train_iterator = iter(train_loader)

            for _ in range(len(train_loader) // max(self.num_gpus, 1)):
                optimizer.zero_grad()
                data_batch = train_dataset.to_device(next(train_iterator), self.device)
                with amp:
                    train_loss = model(data_batch)
                if not torch.isfinite(train_loss):
                    raise RuntimeError(f'Non-finite training loss at epoch {epoch + 1}, iteration {iter_count}')
                if self.use_amp and dev_type == 'cuda':
                    scaler.scale(train_loss).backward()
                    scaler.unscale_(optimizer)
                    self._check_finite_grads(model, f'epoch {epoch + 1}, iter {iter_count}')
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    train_loss.backward()
                    self._check_finite_grads(model, f'epoch {epoch + 1}, iter {iter_count}')
                    optimizer.step()

                loss_val = float(train_loss.detach().cpu())
                results['train_loss'].append(loss_val)
                results['train_step'].append(iter_count)
                self.writer.add_scalar('train_loss', loss_val, iter_count)
                iter_count += 1

                if iter_count % self.train_conf.display_iter == 0 or iter_count == 1:
                    logger.info(f'NLL Loss @ EPOCH {epoch + 1:04d} iter {iter_count:07d} = {loss_val:.4f}')
                if dev_type == 'cuda':
                    torch.cuda.empty_cache()

            lr_scheduler.step()
            if (epoch + 1) % self.train_conf.snapshot_epoch == 0 or (epoch + 1) == self.train_conf.max_epoch:
                snapshot(model, optimizer, self.config, epoch + 1, scheduler=lr_scheduler)

            epoch_mean = float(np.mean(results['train_loss'][-min(len(train_loader), len(results['train_loss'])):]))
            logger.info(f'{"*" * 20} NLL Loss @ epoch {epoch + 1:04d} = {epoch_mean:.5f}')
            if tracking is not None:
                tracking.log({
                    'epoch': epoch + 1,
                    'train/nll': epoch_mean,
                    'train/learning_rate': optimizer.param_groups[0]['lr'],
                    'train/epoch_seconds': time.monotonic() - epoch_start,
                })

        with open(os.path.join(self.config.save_dir, 'train_stats.p'), 'wb') as f_train_stat:
            pickle.dump(results, f_train_stat)
        return results

    def _train_steps(self, tracking=None):
        """Fixed-update step trainer (SBM 96k updates / RQ3 backbones / RQ5 15k updates)."""
        train_dataset = HigenData(
            self.config, self.file_names_train, self.num_train, tag='train'
        )
        model = Graph_Gen_MultiLevels(self.config).to(self.device)
        optimizer = self._build_optimizer(model)
        amp, scaler = self._make_amp()
        dev_type = torch.device(self.device).type

        max_updates = int(self.train_conf.max_updates)
        batch_size = int(self.train_conf.batch_size)
        accumulation = int(self.train_conf.get('accumulation', 1))
        log_every = int(self.train_conf.get('log_every_steps', max(1, max_updates // 100)))
        ckpt_steps = set(int(s) for s in self.train_conf.get('checkpoint_steps', []))
        ckpt_every = int(self.train_conf.get('checkpoint_every_steps', 0))
        ckpt_steps.add(max_updates)

        schedule_cfg = self.train_conf.get('schedule', {'name': 'constant'})
        base_lr = float(self.train_conf.lr)
        stream = _GraphStream(len(train_dataset), seed=self.seed)

        def set_step_lr(step):
            name = schedule_cfg.get('name', 'constant')
            if name == 'constant':
                factor = 1.0
            elif name == 'warmup_cosine':
                warm = int(schedule_cfg.get('warmup_updates', 0))
                ratio = float(schedule_cfg.get('min_lr_ratio', 0.0))
                horizon = int(schedule_cfg.get('horizon_updates', max_updates))
                if warm and step <= warm:
                    factor = step / warm
                else:
                    progress = min(1.0, (step - warm) / max(1, horizon - warm))
                    factor = ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
            else:
                raise ValueError(f'Unsupported LR schedule: {name}')
            for group in optimizer.param_groups:
                group['lr'] = base_lr * factor
            return optimizer.param_groups[0]['lr']

        rolling = []
        t0 = time.monotonic()
        results = defaultdict(list)
        for step in range(1, max_updates + 1):
            model.train()
            lr_now = set_step_lr(step)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accumulation):
                indices = stream.next(batch_size)
                samples = [train_dataset[i] for i in indices]
                batch = train_dataset.to_device(train_dataset.collate_fn(samples), self.device)
                with amp:
                    loss = model(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite training loss at step {step}')
                scaled = loss / accumulation
                if self.use_amp and dev_type == 'cuda':
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                step_loss += float(loss.detach().cpu()) / accumulation
                del batch, loss
            if self.use_amp and dev_type == 'cuda':
                scaler.unscale_(optimizer)
                self._check_finite_grads(model, f'step {step}')
                scaler.step(optimizer)
                scaler.update()
            else:
                self._check_finite_grads(model, f'step {step}')
                optimizer.step()
            if dev_type == 'cuda':
                torch.cuda.empty_cache()

            rolling.append(step_loss)
            results['train_loss'].append(step_loss)
            results['train_step'].append(step)
            self.writer.add_scalar('train_loss', step_loss, step)

            if step == 1 or step % log_every == 0 or step == max_updates:
                mean_loss = float(np.mean(rolling))
                secs = (time.monotonic() - t0) / max(len(rolling), 1)
                logger.info(f'Step {step:07d}/{max_updates:07d} loss={mean_loss:.5f} lr={lr_now:.2e} ({secs:.3f}s/step)')
                if tracking is not None:
                    tracking.log({'step': step, 'train/nll': mean_loss, 'train/learning_rate': lr_now})
                rolling, t0 = [], time.monotonic()

            if step in ckpt_steps or (ckpt_every > 0 and step % ckpt_every == 0):
                snapshot(model, optimizer, self.config, step)

        with open(os.path.join(self.config.save_dir, 'train_stats.p'), 'wb') as f_train_stat:
            pickle.dump(results, f_train_stat)
        return results

    def _materialize_model(self):
        model = Graph_Gen_MultiLevels(self.config).to(self.device)
        warm = HigenData(
            self.config, self.file_names_train, min(self.num_train, max(2, self.train_conf.batch_size)), tag='materialize'
        )
        warm.set_epoch(1)
        count = min(len(warm), max(1, min(2, self.train_conf.batch_size)))
        with torch.no_grad():
            model.eval()
            batch = warm.to_device(warm.collate_fn([warm[i] for i in range(count)]), self.device)
            model(batch)
        return model

    def generate_from_checkpoint(self, checkpoint_path, num_graphs, seed, bn_recalibration=None):
        model = self._materialize_model()
        load_model(model, str(checkpoint_path), self.device)
        model.eval()
        if bn_recalibration == 'parent_gps_cumulative':
            cal_ds = HigenData(
                self.config, self.file_names_train, self.num_train, tag='calibrate'
            )
            model = calibrated_copy(
                model,
                cal_ds,
                batch_size=int(self.train_conf.batch_size),
                seed=int(self.config.get('eval', {}).get('calibration_seed', 9100001)),
                device=self.device,
            )

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.stat_HG_pmf.compute_stat_of_degree(self.graphs_train)
        stat_hg_gen = self.stat_HG_pmf.sample2(num_graphs)
        roots = [
            HG.make_root_graph(
                num_leafnodes=n_node,
                sum_leafedges=sum_edge,
                num_leafedges=num_edge,
                n_levels=n_levels,
                hg_name=f'gen_s{seed}_{i}',
            ).to(self.device)
            for i, (n_levels, n_node, sum_edge, num_edge) in enumerate(stat_hg_gen)
        ]
        hierarchies = []
        batch_size = max(1, int(self.test_conf.get('batch_size', 1)))
        with torch.no_grad():
            for start in range(0, len(roots), batch_size):
                batch_roots = roots[start:start + batch_size]
                gen_batch = model.generate(batch_roots)
                for hg in gen_batch:
                    hierarchies.append(hg.to_networkx(level='all', add_child_cluster=True, add_node_parts=False))
        leaf_graphs = [h[-1] for h in hierarchies if h and h[-1] is not None and len(h[-1]) > 0]
        return hierarchies, leaf_graphs

    def evaluate(self, checkpoint_override=None, tracking=None):
        eval_cfg = self.config.get('eval', None)
        if not eval_cfg:
            return None

        kernel = eval_cfg.get('kernel', 'gaussian_tv')
        metrics = list(eval_cfg.get('metrics', ['degree', 'clustering', '4orbits', 'spectral']))
        scale = float(eval_cfg.get('scale', 1000.0 if kernel == 'gaussian_tv' else 1.0))
        num_gen = int(eval_cfg.get('num_gen', self.test_conf.num_test_gen))
        bn_recal = eval_cfg.get('bn_recalibration', None)
        selection_rule = eval_cfg.get('selection', 'rank_sum')

        if eval_cfg.get('sampling_seeds'):
            seeds = [int(s) for s in eval_cfg.sampling_seeds]
        elif eval_cfg.get('sampling_seed_offset') is not None:
            seeds = [int(self.seed) + int(eval_cfg.sampling_seed_offset)]
        else:
            num_sets = int(eval_cfg.get('num_gen_sets', 3))
            base_seed = int(eval_cfg.get('sampling_seed_base', 1234))
            seeds = [base_seed + 1111 * i for i in range(num_sets)]

        save_dir = Path(self.config.save_dir)
        if checkpoint_override:
            ckpt = Path(checkpoint_override)
            if not ckpt.is_file():
                ckpt = save_dir / f'model_snapshot_{int(checkpoint_override):07d}.pth'
            candidates = [(ckpt.stem, ckpt)]
        else:
            steps = eval_cfg.get('candidate_steps', eval_cfg.get('candidate_epochs', None))
            if steps:
                candidates = [
                    (int(s), save_dir / f'model_snapshot_{int(s):07d}.pth')
                    for s in steps
                    if (save_dir / f'model_snapshot_{int(s):07d}.pth').is_file()
                ]
            else:
                found = sorted(save_dir.glob('model_snapshot_*.pth'))
                candidates = [(int(p.stem.rsplit('_', 1)[1]), p) for p in found]
        if not candidates:
            raise FileNotFoundError(f'No checkpoints found in {save_dir}')

        train_nx = [g[0].to_networkx(level='leaf', add_node_parts=False, add_child_cluster=False) for g in self.graphs_train]
        dev_nx = [g[0].to_networkx(level='leaf', add_node_parts=False, add_child_cluster=False) for g in self.graphs_dev]
        test_nx = [g[0].to_networkx(level='leaf', add_node_parts=False, add_child_cluster=False) for g in self.graphs_test]

        dev_tv = TVMMDReference(dev_nx, metrics=metrics) if kernel == 'gaussian_tv' else None
        test_tv = TVMMDReference(test_nx, metrics=metrics) if kernel == 'gaussian_tv' else None

        def score_split(ref_graphs, gen_graphs, tv_ref):
            if kernel == 'gaussian_tv':
                return tv_ref.score(gen_graphs, scale=scale)
            if kernel == 'gaussian_emd':
                return score_emd_mmd(ref_graphs, gen_graphs, metrics=metrics)
            if kernel == 'laplacian_tv_psd':
                full = score_psd_protocol(
                    ref_graphs,
                    gen_graphs,
                    bandwidth=float(eval_cfg.get('bandwidth', 1.0)),
                    clustering_bins=int(eval_cfg.get('clustering_bins', 100)),
                    train_graphs=train_nx,
                )
                return full
            raise ValueError(f'Unsupported eval.kernel: {kernel}')

        history = []
        gen_cache = {}
        for label, ckpt in candidates:
            val_rows = []
            gen_sets = {}
            for s in seeds:
                _, leaves = self.generate_from_checkpoint(ckpt, num_gen, s, bn_recalibration=bn_recal)
                gen_sets[s] = leaves
                val_rows.append(score_split(dev_nx, leaves, dev_tv))
            score_keys = ['degree', 'clustering'] if kernel == 'laplacian_tv_psd' else metrics
            val_mean = {m: float(np.mean([r[m] for r in val_rows])) for m in score_keys}
            history.append({'step': label, 'checkpoint': str(ckpt), 'validation': val_mean})
            gen_cache[str(ckpt)] = gen_sets

        score_keys = ['degree', 'clustering'] if kernel == 'laplacian_tv_psd' else metrics
        selected = select_checkpoint(history, rule=selection_rule, metrics=score_keys)
        final = history[-1]
        summary = {
            'dataset': self.dataset_conf.name,
            'seed': self.seed,
            'kernel': kernel,
            'scale': scale,
            'sampling_seeds': seeds,
            'num_gen': num_gen,
            'selection_rule': selection_rule,
            'candidates': history,
        }

        for name, entry in (('selected', selected), ('final', final)):
            per_seed = []
            for s, leaves in gen_cache[entry['checkpoint']].items():
                row = score_split(test_nx, leaves, test_tv)
                per_seed.append({'seed': s, 'metrics': row})
            test_mean = {m: float(np.mean([r['metrics'][m] for r in per_seed])) for m in score_keys}
            test_std = {
                m: float(np.std([r['metrics'][m] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0
                for m in score_keys
            }
            block = {
                'step': entry['step'],
                'checkpoint': entry['checkpoint'],
                'validation': entry['validation'],
                'test_mean': test_mean,
                'test_std': test_std,
                'per_seed': per_seed,
            }
            if eval_cfg.get('compute_diversity', False) and kernel != 'laplacian_tv_psd':
                first_set = next(iter(gen_cache[entry['checkpoint']].values()))
                block['diversity'] = compute_diversity(first_set, train_graphs=train_nx)
            summary[name] = block

        if eval_cfg.get('real_vs_real', False):
            summary['real_vs_real'] = real_vs_real_reference(
                train_nx,
                test_nx,
                kernel=kernel,
                metrics=score_keys,
                scale=scale,
                num_draws=int(eval_cfg.get('real_vs_real_draws', 200)),
                seed=int(eval_cfg.get('real_vs_real_seed', 1234)),
            )

        if eval_cfg.get('baselines'):
            bl_seed = int(eval_cfg.get('baseline_seed', seeds[0]))
            bl_sets = random_baselines(
                train_nx,
                seed=bl_seed,
                count=num_gen,
                attempts_per_edge=int(eval_cfg.get('baseline_attempts_per_edge', 20)),
            )
            summary['baselines'] = {
                bname: score_split(test_nx, bl_sets[bname], test_tv)
                for bname in eval_cfg.baselines
                if bname in bl_sets
            }

        out_path = save_dir / 'evaluation_summary.json'
        out_path.write_text(json.dumps(summary, indent=2) + '\n')
        logger.info(f'Evaluation summary written to {out_path}')
        if tracking is not None:
            for tag_name in ('selected', 'final'):
                tracking.summary.update({
                    f'{tag_name}/test_{m}': v for m, v in summary[tag_name]['test_mean'].items()
                })
        return summary

    def test(self, save_graphs=True, make_compact=True):
        """Legacy single-checkpoint generation entry point (`main.py -t`)."""
        visualize_level = 'all'
        model = self._materialize_model()
        model_file = os.path.join(self.test_conf.test_model_dir, self.test_conf.test_model_name)
        load_model(model, model_file, self.device)
        model.eval()

        sampling_seed = self.test_conf.get('sampling_seed', None)
        if sampling_seed is not None:
            random.seed(sampling_seed)
            np.random.seed(sampling_seed)
            torch.manual_seed(sampling_seed)

        self.stat_HG_pmf.compute_stat_of_degree(self.graphs_train)
        stat_HG_gen = self.stat_HG_pmf.sample2(self.num_test_gen)
        g_root_gen = [
            HG.make_root_graph(
                num_leafnodes=n_node_, sum_leafedges=sum_edge_, num_leafedges=num_edge_,
                n_levels=n_levels, hg_name=f'gen{i_sample}',
            ).to(self.device)
            for i_sample, (n_levels, n_node_, sum_edge_, num_edge_) in enumerate(stat_HG_gen)
        ]

        HG_gen_nx_ls = []
        num_test_batch = int(np.ceil(self.num_test_gen / self.test_conf.batch_size))
        for ii in tqdm(range(num_test_batch)):
            b0 = ii * self.test_conf.batch_size
            b1 = min((ii + 1) * self.test_conf.batch_size, self.num_test_gen)
            with torch.no_grad():
                HG_gen_ = model.generate(g_root_gen[b0:b1])
                HG_gen_nx_ls += [
                    HG_.to_networkx(level=visualize_level, add_child_cluster=True, add_node_parts=False)
                    for HG_ in HG_gen_
                ]

        epoch = int(self.test_conf.test_model_name.split('_')[2].split('.')[0])
        if save_graphs:
            fname = os.path.join(self.config.save_dir, f'gen_graphs_epoch_{epoch:07d}.pickle.xz')
            with lzma.open(fname, 'wb') as f:
                pickle.dump(HG_gen_nx_ls, f)

        if self.is_vis:
            save_name = os.path.join(self.config.save_dir, f'gen_graphs_epoch_{epoch:07d}.png')
            draw_HG_list_separate(HG_gen_nx_ls[:self.num_vis], fname=save_name[:-4], is_single=True, layout='spring')

    def store_test_dev(self):
        visualize_level = 'all'
        self.stat_HG_pmf.compute_stat_of_degree(self.graphs_train)
        save_folder = os.path.join(self.config.dataset.data_path, f'DEV_TEST/{self.config.dataset.name}')
        os.makedirs(save_folder, exist_ok=True)
        if self.is_vis:
            save_name = os.path.join(save_folder, 'train_graphs.png')
            HG_tr_nx = [HG_[0].to_networkx(level=visualize_level, add_node_parts=False, add_child_cluster=True) for HG_ in self.graphs_dev]
            draw_HG_list_separate(HG_tr_nx[:min(self.num_vis, len(self.graphs_train))], fname=save_name[:-4], is_single=True, layout='spring')
        HG_dev_nx = [HG_[0].to_networkx(level=visualize_level, add_node_parts=True, add_child_cluster=True) for HG_ in self.graphs_dev]
        HG_test_nx = [HG_[0].to_networkx(level=visualize_level, add_node_parts=True, add_child_cluster=True) for HG_ in self.graphs_test]
        with lzma.open(os.path.join(save_folder, 'dev_graphs.pickle.xz'), 'wb') as f:
            pickle.dump(HG_dev_nx, f)
        with lzma.open(os.path.join(save_folder, 'test_graphs.pickle.xz'), 'wb') as f:
            pickle.dump(HG_test_nx, f)
