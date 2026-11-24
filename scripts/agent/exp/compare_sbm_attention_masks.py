import json
from pathlib import Path
import numpy as np
import torch
from torch_geometric.utils import to_dense_adj, to_dense_batch
from utils.arg_helper import get_config
from utils.attention import bipart_attention_mask
from higen_runner import HiGeN_Runner
from utils.higen_data import HigenData

output = Path('exp/sbm-biased-checks')
output.mkdir(exist_ok=True)
config = get_config('configs/paper_candidate_SBM_higen.yaml', exp_dir=str(output/'mask-comparison-runtime'), gpu=-1)
config.use_amp = False
config.verbose = 0
runner = HiGeN_Runner(config)
rows = []
for split, files in [('train', runner.file_names_train), ('validation', runner.file_names_dev)]:
    dataset = HigenData(config, files, len(files), tag=split)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=dataset.collate_fn)
    total = mismatch = nontrivial = pairs = 0
    for levels in loader:
        for _, batch, parent in levels:
            if batch is None:
                continue
            new = bipart_attention_mask(batch, parent)
            edges = torch.cat([batch.edge_index, batch.edge_index_dense, batch.edge_index_aug], dim=1)
            allowed = to_dense_adj(edges, batch=batch.batch, max_num_nodes=new.shape[-1]).bool()
            allowed |= torch.eye(new.shape[-1], dtype=torch.bool).unsqueeze(0)
            _, valid = to_dense_batch(batch.parent_node_id, batch.batch)
            scope = valid.unsqueeze(2) & valid.unsqueeze(1)
            mismatch += int(((~allowed != new) & scope).sum())
            nontrivial += int((new & scope).any(dim=2).any(dim=1).sum())
            total += new.shape[0]
            pairs += int(scope.sum())
    rows.append({'split': split, 'bipartite_graphs': total, 'real_node_pairs_compared': pairs,
                 'different_attention_decisions': mismatch, 'nontrivial_masks': nontrivial})
runner.writer.close()
(output/'legacy_mask_comparison.json').write_text(json.dumps(rows, indent=2)+'\n')
print(json.dumps(rows))
assert all(row['different_attention_decisions']==0 for row in rows)
