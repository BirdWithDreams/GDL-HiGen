"""Experimental standalone exact-budget leaf sampler; not wired into HiGen."""
import math


def _logadd(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(min(a, b) - m))


def conditional_table(probabilities, remaining):
    """Log probabilities of suffixes containing at most k successes."""
    p = [float(x) for x in probabilities]
    if not isinstance(remaining, int) or isinstance(remaining, bool) or remaining < 0:
        raise ValueError('remaining must be a nonnegative integer')
    if any(not math.isfinite(x) or x < 0 or x > 1 for x in p):
        raise ValueError('invalid Bernoulli probability')
    r = min(remaining, len(p))
    table = [[-math.inf] * (r + 1) for _ in range(len(p) + 1)]
    table[-1] = [0.0] * (r + 1)
    for i in range(len(p) - 1, -1, -1):
        log0 = math.log1p(-p[i]) if p[i] < 1 else -math.inf
        log1 = math.log(p[i]) if p[i] > 0 else -math.inf
        for k in range(r + 1):
            a = log0 + table[i + 1][k]
            b = log1 + table[i + 1][k - 1] if k else -math.inf
            table[i][k] = _logadd(a, b)
    if table[0][r] == -math.inf:
        raise ValueError('zero-probability conditioning event')
    return p, table, r


def sample_row(probabilities, remaining, rng):
    """Draw from the independent Bernoulli row conditioned on its budget."""
    p, table, k = conditional_table(probabilities, remaining)
    row = []
    for i, probability in enumerate(p):
        log1 = math.log(probability) if probability > 0 else -math.inf
        log_mass1 = log1 + table[i + 1][k - 1] if k else -math.inf
        q = math.exp(log_mass1 - table[i][k]) if log_mass1 != -math.inf else 0.0
        if not math.isfinite(q) or q < 0 or q > 1 + 1e-12:
            raise ArithmeticError('unstable conditional probability')
        draw = int(rng.random() < min(q, 1.0))
        row.append(draw)
        k -= draw
    return row


def generate_part(budget, cap, probability_rows, rng, part_id=0):
    """Synthetic diagnostic using supplied per-step probabilities, not a model forward."""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError('budget must be a nonnegative integer')
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        raise ValueError('cap must be a positive integer')
    edges, trace, nodes = [], [], 1
    while len(edges) < budget and nodes < cap:
        probabilities = list(probability_rows(nodes))
        if len(probabilities) != nodes:
            raise ValueError('one probability is required per existing node')
        row = sample_row(probabilities, budget - len(edges), rng)
        edges.extend((nodes, j) for j, value in enumerate(row) if value)
        nodes += 1
        trace.append({'nodes': nodes, 'row': row, 'weight': len(edges)})
    if len(edges) != budget:
        raise RuntimeError(f'part {part_id}: cap {cap}, budget {budget}, weight {len(edges)}')
    kept = sorted({node for edge in edges for node in edge}) or [0]
    mapping = {old: new for new, old in enumerate(kept)}
    return {'nodes_before_cleanup': nodes, 'kept_nodes': kept,
            'edges': [(mapping[u], mapping[v]) for u, v in edges], 'trace': trace}
