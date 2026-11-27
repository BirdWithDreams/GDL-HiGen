"""Capture pre-normalization loss terms without editing the model implementation."""
from contextlib import contextmanager
from types import MethodType

import torch


@contextmanager
def capture_raw_terms(model):
    """Temporarily wrap each predictor's aggregation method for one evaluation."""
    records, patched = [], []
    try:
        for level, generator in enumerate(model.graph_gen_levels):
            for name in ('link_pred_part', 'link_pred_bp'):
                predictor = getattr(generator, name, None)
                if predictor is None:
                    continue
                original = predictor.get_nll_avg_level
                def wrapper(self, nll, batch, part_bipart, post_mixture=False,
                            *, _original=original, _level=level):
                    if not torch.isfinite(nll).all():
                        raise ValueError(f'Non-finite pre-normalization {part_bipart} terms at level {_level}')
                    if not torch.isfinite(batch.label).all():
                        raise ValueError(f'Non-finite {part_bipart} labels at level {_level}')
                    entry = {'level': _level, 'component': part_bipart,
                             'post_mixture': bool(post_mixture),
                             'raw_nll': nll.detach().cpu().reshape(-1).tolist(),
                             'raw_shape': list(nll.shape),
                             'candidate_edges_per_sample': batch.num_aug_edges.detach().cpu().reshape(-1).tolist(),
                             'label_count': int(batch.label.numel())}
                    if part_bipart == 'part':
                        entry['part_ids'] = batch.part_id.detach().cpu().reshape(-1).tolist()
                        entry['prefix_sizes'] = batch.num_nodes_aug_graph.detach().cpu().reshape(-1).tolist()
                    records.append(entry)
                    result = _original(nll, batch, part_bipart, post_mixture=post_mixture)
                    if not torch.isfinite(result).all():
                        raise ValueError(f'Non-finite returned {part_bipart} loss at level {_level}')
                    return result
                predictor.get_nll_avg_level = MethodType(wrapper, predictor)
                patched.append((predictor, original))
        yield records
    finally:
        for predictor, original in patched:
            predictor.get_nll_avg_level = original


@contextmanager
def check_probability_terms():
    """Fail before and after original probability helpers, before normalization."""
    import model_higen
    originals = {}
    def check(value):
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError('Non-finite probability helper input or output')
    try:
        for name in ('get_nll_binomial', 'get_nll_multinomial', 'get_mixture_nll'):
            original = getattr(model_higen, name)
            originals[name] = original
            def wrapper(*args, _fn=original, **kwargs):
                for value in list(args) + list(kwargs.values()): check(value)
                result = _fn(*args, **kwargs)
                check(result)
                return result
            setattr(model_higen, name, wrapper)
        yield
    finally:
        for name, original in originals.items(): setattr(model_higen, name, original)
