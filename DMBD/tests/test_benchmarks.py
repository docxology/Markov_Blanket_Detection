"""
Tests for the benchmark helpers in ``DMBD/benchmarks``.
"""

import unittest

import numpy as np

from benchmarks.legacy import LegacyMarkovBlanket
from benchmarks.metrics import Tally, score_lagged, score_static, summarize_lagged, summarize_static
from benchmarks.synthetic import (dag_roles, random_dag, random_var1, sample_linear_gaussian,
                                  sample_var1, topological_order, true_cpdag)


class TestSynthetic(unittest.TestCase):

    def setUp(self):
        # X0 -> X1, X0 -> X2, X1 -> X3 <- X2 (the static test fixture's graph)
        self.B = np.zeros((5, 5))
        self.B[1, 0], self.B[2, 0], self.B[3, 1], self.B[3, 2] = 0.7, 0.6, 0.5, 0.5

    def test_true_cpdag_orients_only_the_collider(self):
        G = true_cpdag(self.B)
        self.assertTrue(G[1, 3] and not G[3, 1])          # X1 -> X3
        self.assertTrue(G[2, 3] and not G[3, 2])          # X2 -> X3
        self.assertTrue(G[0, 1] and G[1, 0])              # X0 - X1 undirected
        self.assertTrue(G[0, 2] and G[2, 0])              # X0 - X2 undirected
        self.assertFalse(G[0, 4] or G[4, 0])

    def test_dag_roles(self):
        self.assertEqual(dag_roles(self.B, 1), {'parents': [0], 'children': [3],
                                                'spouses': [2], 'blanket': [0, 2, 3]})

    def test_random_dag_is_acyclic_and_reproducible(self):
        B1 = random_dag(12, 2.0, np.random.default_rng(3))
        B2 = random_dag(12, 2.0, np.random.default_rng(3))
        np.testing.assert_array_equal(B1, B2)
        self.assertEqual(sorted(topological_order(B1)), list(range(12)))

    def test_var1_is_stable(self):
        A = random_var1(6, np.random.default_rng(0))
        self.assertLess(max(abs(np.linalg.eigvals(A))), 0.9 + 1e-9)
        self.assertEqual(sample_var1(A, 50, np.random.default_rng(0)).shape, (50, 6))


class TestLegacyHeuristic(unittest.TestCase):

    def test_legacy_never_reports_a_parent(self):
        """Proposition 2: the legacy parent criterion repeats a test already passed."""
        rng = np.random.default_rng(11)
        for _ in range(5):
            B = random_dag(8, 2.5, rng)
            X = sample_linear_gaussian(B, 300, rng)
            legacy = LegacyMarkovBlanket(X)
            for t in range(8):
                self.assertEqual(legacy.detect_blanket(t)[0], [])


class TestMetrics(unittest.TestCase):

    def test_perfect_static_estimate(self):
        B = np.zeros((4, 4))
        B[2, 0] = B[2, 1] = B[3, 2] = 0.8   # 0 -> 2 <- 1, 2 -> 3: all identifiable
        estimates = {t: {**{k: v for k, v in dag_roles(B, t).items() if k != 'blanket'},
                         'undirected': []} for t in range(4)}
        tally = Tally()
        score_static(B, estimates, tally)
        summary = summarize_static(tally)
        self.assertEqual(summary['blanket_f1'], 1.0)
        self.assertEqual(summary['identifiable_orientation_accuracy'], 1.0)
        self.assertEqual(summary['reversal_rate'], 0.0)
        self.assertTrue(np.isnan(summary['unidentifiable_overclaim_rate']))

    def test_lagged_scores(self):
        A = np.array([[0.5, 0.0], [0.4, 0.3]])
        tally = Tally()
        score_lagged(A, {0: [0, 1], 1: [0, 1]}, tally)
        summary = summarize_lagged(tally)
        self.assertAlmostEqual(summary['lag_precision'], 3 / 4)
        self.assertEqual(summary['lag_recall'], 1.0)


if __name__ == '__main__':
    unittest.main()
