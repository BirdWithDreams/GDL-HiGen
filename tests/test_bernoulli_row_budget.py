import math
import random
import unittest

from utils.bernoulli_row_budget import conditional_table, generate_part, sample_row


class FixedRng:
    def __init__(self, draws):
        self.draws = iter(draws)

    def random(self):
        return next(self.draws)


class RowBudgetTests(unittest.TestCase):
    def test_hand_computed_joint_probabilities_and_sampling(self):
        # p=(1/2,1/2), r=1: rows 00, 01, 10 each have mass 1/3.
        _, table, _ = conditional_table([0.5, 0.5], 1)
        self.assertAlmostEqual(math.exp(table[0][1]), 0.75)
        self.assertEqual(sample_row([0.5, 0.5], 1, FixedRng([0.2, 0.9])), [1, 0])
        self.assertEqual(sample_row([0.5, 0.5], 1, FixedRng([0.5, 0.2])), [0, 1])
        self.assertEqual(sample_row([0.5, 0.5], 1, FixedRng([0.5, 0.8])), [0, 0])
        # Nonuniform: P(first=1 | <=1) = .2*.3 / (.8*.3+.8*.7+.2*.3).
        self.assertEqual(sample_row([0.2, 0.7], 1, FixedRng([0.069, 0.9])), [1, 0])
        self.assertEqual(sample_row([0.2, 0.7], 1, FixedRng([0.071, 0.9])), [0, 0])

    def test_unconstrained_and_zero_probability(self):
        self.assertEqual(sample_row([1, 0], 2, FixedRng([0.5, 0.5])), [1, 0])
        with self.assertRaisesRegex(ValueError, 'zero-probability'):
            sample_row([1, 1], 1, random.Random(1))
        for value in (float('nan'), -0.1, 1.1):
            with self.assertRaises(ValueError):
                conditional_table([value], 1)
        # Tiny feasible mass must remain representable in log space.
        self.assertEqual(sample_row([1 - 1e-12] * 20, 0, random.Random(1)), [0] * 20)

    def test_zero_budget_singleton_and_no_model_query(self):
        result = generate_part(0, 1, lambda _: self.fail('unexpected query'), random.Random(1))
        self.assertEqual((result['kept_nodes'], result['edges'], result['trace']), ([0], [], []))

    def test_equality_cleanup_and_budget(self):
        # Zero first row creates an isolate; the second row reaches equality.
        result = generate_part(1, 4, lambda n: [0] if n == 1 else [0, 1], random.Random(2))
        self.assertEqual(result['trace'][-1]['weight'], 1)
        self.assertEqual(result['nodes_before_cleanup'], 3)
        self.assertEqual(result['kept_nodes'], [1, 2])
        self.assertEqual(len(result['edges']), 1)

    def test_cap_and_invalid_inputs(self):
        with self.assertRaisesRegex(RuntimeError, 'part 7: cap 3, budget 1, weight 0'):
            generate_part(1, 3, lambda n: [0] * n, random.Random(1), part_id=7)
        for budget, cap in [(-1, 2), (1, 0), (1.5, 2)]:
            with self.assertRaises(ValueError):
                generate_part(budget, cap, lambda n: [0] * n, random.Random(1))

    def test_empirical_distribution(self):
        rng = random.Random(2026)
        counts = {(0, 0): 0, (0, 1): 0, (1, 0): 0}
        for _ in range(12000):
            counts[tuple(sample_row([0.5, 0.5], 1, rng))] += 1
        for count in counts.values():
            self.assertLess(abs(count / 12000 - 1 / 3), 0.02)


if __name__ == '__main__':
    unittest.main()
