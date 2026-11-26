"""Prespecified descriptive hub diagnostics on positive-edge binary topology."""
import math

import numpy as np

from utils.structural_metrics import binary_projection


def hub_properties(graph):
    graph = binary_projection(graph)
    degrees = np.array(list(dict(graph.degree()).values()), dtype=float)
    n = len(degrees)
    if n == 0:
        raise ValueError('Hub diagnostics require a nonempty graph')
    total = degrees.sum()
    maximum = degrees.max()
    top = max(1, math.ceil(.1*n))
    return {'max_degree': int(maximum), 'normalized_max_degree': float(maximum/max(n-1, 1)),
            'degree_q90': float(np.quantile(degrees, .9)),
            'fraction_degree_ge8': float(np.mean(degrees >= 8)),
            'fraction_degree_ge12': float(np.mean(degrees >= 12)),
            'degree_mass_share_ge8': float(degrees[degrees >= 8].sum()/total) if total else 0.,
            'top10pct_degree_share': float(np.sort(degrees)[-top:].sum()/total) if total else 0.,
            'degree_gini': float(np.abs(degrees[:, None]-degrees).sum()/(2*n*total)) if total else 0.,
            'degree_centralization': float((maximum-degrees).sum()/((n-1)*(n-2))) if n > 2 else 0.,
            'degree_ccdf': [float(np.mean(degrees >= k)) for k in range(int(maximum)+1)]}


def hub_summary(graphs):
    properties = [hub_properties(g) for g in graphs]
    keys = [key for key in properties[0] if key != 'degree_ccdf']
    return {'definition': 'Binary positive-edge projection, all nodes retained; thresholds 8 and 12 fixed before evaluation. '
                          'Top decile uses ceil(0.1*N); degree-mass share sums degrees (not unique incident edges). '
                          'Gini=sum_i,j|d_i-d_j|/(2*N*sum(d)); Freeman centralization=sum(max(d)-d)/((N-1)(N-2)).',
            'mean': {key: float(np.mean([p[key] for p in properties])) for key in keys},
            'per_graph': properties}
