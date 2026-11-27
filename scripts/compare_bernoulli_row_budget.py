"""Controlled synthetic comparison against the actual existing prediction branch."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_bernoulli_stopping import BernoulliStoppingTests
from utils.bernoulli_row_budget import generate_part, sample_row


def main():
    existing = BernoulliStoppingTests()
    cases = {}
    for name, budget, row in [('equality', 1, [0., 0.]),
                              ('overshoot', 1, [1., 1.]),
                              ('zero_budget', 0, [0.])]:
        part = existing.sample(budget, row)
        cases[name] = {'budget': budget, 'injected_row': row,
                       'existing_weight': part.adj(True).tril().sum().item(),
                       'existing_completed': bool(part.is_completed)}
    # Candidate trace: a zero row then a row reaching equality; cleanup removes node 0.
    cases['candidate_generation'] = generate_part(
        1, 4, lambda n: [0.] if n == 1 else [0., 1.], random.Random(17))
    cases['candidate_zero_budget'] = generate_part(0, 1, lambda n: [], random.Random(17))
    # Same probabilities, separate random draws: report frequencies rather than paired draws.
    rng = random.Random(2026)
    frequencies = {'00': 0, '01': 0, '10': 0, '11': 0}
    for _ in range(12000):
        row = sample_row([0.5, 0.5], 1, rng)
        frequencies[''.join(map(str, row))] += 1
    cases['row_distribution'] = {'probabilities': [0.5, 0.5], 'remaining': 1,
                                 'candidate_seed': 2026, 'draws': 12000,
                                 'candidate_counts': frequencies,
                                 'existing_exact_probabilities': {'00': .25, '01': .25, '10': .25, '11': .25},
                                 'candidate_exact_probabilities': {'00': 1/3, '01': 1/3, '10': 1/3, '11': 0}}
    print(json.dumps(cases, indent=2))


if __name__ == '__main__':
    main()
