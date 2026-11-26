"""Training-only, disposable parent-GPS BN recalibration. No weight updates."""
import copy
import numpy as np
import torch
from scripts import protocol_training as t

POLICY='train_only_parent_gps_cumulative_v1'
CALIBRATION_SEED=9100001


def select_parent_gps(name,module):
    return isinstance(module,torch.nn.modules.batchnorm._BatchNorm) and 'gnn_parent_mdl' in name and '.GNN_model.layers.' in name


def calibrated_copy(model,train,batch_size,seed=CALIBRATION_SEED):
    """One complete canonical-order TRAIN pass; batch-stat BN, dropout off.

    Selected BN buffers reset, cumulative moving averages (momentum=None).
    Their learned affine parameters remain frozen. Original model, dataset RNG
    and global RNG are restored/unchanged. Returned copy uses ordinary eval.
    """
    saved=t.rng_state(train)
    clone=copy.deepcopy(model);clone.eval()
    selected={n:m for n,m in clone.named_modules() if select_parent_gps(n,m)}
    if not selected:raise ValueError('No parent GPS BatchNorm modules selected')
    before=t.parameter_inventory(clone)
    original_momenta={n:m.momentum for n,m in selected.items()}
    try:
        t.seed_all(seed);train.np_rand=np.random.RandomState(seed)
        for module in selected.values():
            module.reset_running_stats();module.momentum=None;module.train()
        with torch.no_grad():
            for start in range(0,len(train),batch_size):
                batch=train.collate_fn([train[i] for i in range(start,min(start+batch_size,len(train)))])
                value=clone(train.to_device(batch,'cpu'))
                if not torch.isfinite(value):raise FloatingPointError('Nonfinite training-only calibration loss')
        if t.parameter_inventory(clone)!=before:raise RuntimeError('Calibration changed learned parameters/materialized a lazy branch')
        if any(not torch.isfinite(m.running_mean).all() or not torch.isfinite(m.running_var).all() for m in selected.values()):raise FloatingPointError('Nonfinite calibration buffers')
        counts={n:int(m.num_batches_tracked) for n,m in selected.items()}
        if any(v==0 for v in counts.values()):raise RuntimeError('Selected BN not exercised by training bank')
    finally:
        for name,module in selected.items():module.momentum=original_momenta[name]
        clone.eval();t.restore_rng(saved,train)
    return clone,dict(policy=POLICY,target_seed=seed,batch_size=batch_size,training_graph_count=len(train),
                     batches=(len(train)+batch_size-1)//batch_size,dropout=False,passes=1,
                     running_statistic_rule='reset then equal-batch cumulative averages; not exact population-weighted moments',
                     calibrated_module_counts=counts,parameters_unchanged=True)
