"""Training-only, disposable parent-GPS BatchNorm recalibration (RQ5 protocol)."""
import copy
import random
import numpy as np
import torch


def select_parent_gps_bn(name, module):
    return (
        isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        and 'gnn_parent_mdl' in name
        and '.GNN_model.layers.' in name
    )


def calibrated_copy(model, dataset, batch_size, seed=9100001, device=None):
    """Return a copy of `model` with parent-GPS BN buffers recalibrated on `dataset`.

    Uses one canonical-order pass over `dataset` with cumulative moving averages
    (momentum=None) and dropout disabled. Learned parameters and caller RNG state
    are left untouched.
    """
    device = device or next(model.parameters()).device
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    ds_state = dataset.np_rand.get_state() if hasattr(dataset, 'np_rand') else None

    clone = copy.deepcopy(model)
    clone.eval()
    selected = {n: m for n, m in clone.named_modules() if select_parent_gps_bn(n, m)}
    if not selected:
        return clone

    original_momenta = {n: m.momentum for n, m in selected.items()}
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if hasattr(dataset, 'np_rand'):
            dataset.np_rand = np.random.RandomState(seed)
        for module in selected.values():
            module.reset_running_stats()
            module.momentum = None
            module.train()
        with torch.no_grad():
            for start in range(0, len(dataset), batch_size):
                items = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
                batch = dataset.to_device(dataset.collate_fn(items), device)
                loss = clone(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss during parent-GPS BN recalibration')
        for name, module in selected.items():
            if not (torch.isfinite(module.running_mean).all() and torch.isfinite(module.running_var).all()):
                raise FloatingPointError(f'Non-finite BN buffers after recalibration in {name}')
    finally:
        for name, module in selected.items():
            module.momentum = original_momenta[name]
        clone.eval()
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(th_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if ds_state is not None:
            dataset.np_rand.set_state(ds_state)
    return clone
