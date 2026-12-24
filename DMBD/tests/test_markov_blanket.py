"""
Tests for the MarkovBlanket and DynamicMarkovBlanket classes.
"""

import itertools
import unittest
import warnings

import numpy as np
import pandas as pd
import torch

from framework.markov_blanket import (
    DynamicMarkovBlanket,
    MarkovBlanket,
    apply_meek_rules,
    fisher_z_pvalue,
    partial_correlation,
    safe_correlation_matrix,
)


def make_static_fixture(n_samples: int = 100, seed: int = 42) -> pd.DataFrame:
    """Seeded linear-Gaussian fixture: X0 -> X1, X0 -> X2, X1 -> X3 <- X2; X4 isolated."""
    np.random.seed(seed)
    n_vars = 5
    data = np.zeros((n_samples, n_vars))
    data[:, 0] = np.random.randn(n_samples)  # X0
    data[:, 4] = np.random.randn(n_samples)  # X4 (independent)
    data[:, 1] = 0.7 * data[:, 0] + 0.3 * np.random.randn(n_samples)  # X1 depends on X0
    data[:, 2] = 0.6 * data[:, 0] + 0.4 * np.random.randn(n_samples)  # X2 depends on X0
    data[:, 3] = 0.5 * data[:, 1] + 0.5 * data[:, 2] + 0.3 * np.random.randn(n_samples)  # X3
    return pd.DataFrame(data, columns=[f'X{i}' for i in range(n_vars)])


class TestMarkovBlanket(unittest.TestCase):
    """Tests for the MarkovBlanket class."""

    def setUp(self):
        """Set up test cases."""
        self.data = make_static_fixture()
        self.mb = MarkovBlanket(self.data)

        # Roles in the generating DAG.
        # X0: parents=[], children=[1,2], spouses=[]
        # X1: parents=[0], children=[3], spouses=[2]
        # X2: parents=[0], children=[3], spouses=[1]
        # X3: parents=[1,2], children=[], spouses=[]
        # X4: parents=[], children=[], spouses=[]
        self.expected_parents = {0: [], 1: [0], 2: [0], 3: [1, 2], 4: []}
        self.expected_children = {0: [1, 2], 1: [3], 2: [3], 3: [], 4: []}
        self.expected_spouses = {0: [], 1: [2], 2: [1], 3: [], 4: []}

        # What observational data can identify: the Markov equivalence class
        # (CPDAG). X1 -> X3 <- X2 is an unshielded collider and is oriented,
        # but X1 -> X0 -> X2 and X2 -> X0 -> X1 imply the same independencies
        # as the generating DAG, so the X0 edges stay undirected.
        self.expected_roles = {
            0: {'parents': [], 'children': [], 'spouses': [], 'undirected': [1, 2]},
            1: {'parents': [], 'children': [3], 'spouses': [2], 'undirected': [0]},
            2: {'parents': [], 'children': [3], 'spouses': [1], 'undirected': [0]},
            3: {'parents': [1, 2], 'children': [], 'spouses': [], 'undirected': []},
            4: {'parents': [], 'children': [], 'spouses': [], 'undirected': []},
        }

    def test_detect_blanket(self):
        """Oriented roles match the identifiable part of the generating graph."""
        for i in range(5):
            parents, children, spouses = self.mb.detect_blanket(i)
            expected = self.expected_roles[i]
            self.assertEqual(parents, expected['parents'], f"Parents incorrect for X{i}")
            self.assertEqual(children, expected['children'], f"Children incorrect for X{i}")
            self.assertEqual(spouses, expected['spouses'], f"Spouses incorrect for X{i}")

    def test_detect_roles_match_markov_equivalence_class(self):
        """Every role, including unoriented neighbours, matches the CPDAG."""
        for i in range(5):
            roles = self.mb.detect_roles(i)
            for key, value in self.expected_roles[i].items():
                self.assertEqual(roles[key], value, f"{key} incorrect for X{i}")

    def test_blanket_membership_matches_dag(self):
        """Blanket membership is identifiable and equals the DAG blanket."""
        for i in range(5):
            dag_blanket = sorted(set(self.expected_parents[i] + self.expected_children[i]
                                     + self.expected_spouses[i]))
            self.assertEqual(self.mb.classify_nodes(i)['blanket'], dag_blanket)

    def test_oriented_roles_never_contradict_dag(self):
        """An oriented edge is never reversed relative to the generating DAG."""
        for i in range(5):
            roles = self.mb.detect_roles(i)
            for p in roles['parents']:
                self.assertIn(p, self.expected_parents[i])
            for c in roles['children']:
                self.assertIn(c, self.expected_children[i])
            for u in roles['undirected']:
                self.assertIn(u, self.expected_parents[i] + self.expected_children[i])

    def test_classify_nodes(self):
        """Test classify_nodes method."""
        classifications = self.mb.classify_nodes(0)
        self.assertEqual(classifications['internal'], [0])
        self.assertEqual(set(classifications['blanket']), {1, 2})
        self.assertEqual(set(classifications['external']), {3, 4})
        self.assertEqual(classifications['undirected'], [1, 2])

        classifications = self.mb.classify_nodes(3)
        self.assertEqual(classifications['internal'], [3])
        self.assertEqual(set(classifications['blanket']), {1, 2})
        self.assertEqual(set(classifications['external']), {0, 4})

    def test_learn_structure_is_cached_and_reports_tests(self):
        """The graph is learned once and shared across targets."""
        first = self.mb.learn_structure()
        n_tests = self.mb.n_ci_tests
        self.mb.detect_roles(3)
        self.assertIs(self.mb.learn_structure(), first)
        self.assertEqual(self.mb.n_ci_tests, n_tests)
        self.assertGreater(first['n_ci_tests'], 0)
        self.assertEqual(first['conflicts'], [])
        self.assertEqual(first['sepsets'][frozenset((1, 2))], frozenset({0}))

    def test_structure_is_invariant_to_column_order(self):
        """The skeleton and the max-p orientation do not depend on column order."""
        G = self.mb.learn_structure()['cpdag']
        for perm in itertools.permutations(range(5)):
            perm = list(perm)
            G_perm = MarkovBlanket(self.data.iloc[:, perm]).learn_structure()['cpdag']
            np.testing.assert_array_equal(G_perm, G[np.ix_(perm, perm)])

    def test_classic_sepset_rule_is_order_dependent_here(self):
        """With the first-found separating set, column order changes the result.

        At n = 100 the collider X1 -> X3 <- X2 nearly cancels the X0-induced
        correlation (population partial correlation of X1, X2 given X3 is
        0.08), so X1 _||_ X2 | X3 is accepted. Whether {X0} or {X3} is found
        first then decides the orientation, which the max-p rule avoids.
        """
        perm = [3, 1, 4, 0, 2]
        original = MarkovBlanket(self.data, collider_rule='sepset')
        permuted = MarkovBlanket(self.data.iloc[:, perm], collider_rule='sepset')
        G = original.learn_structure()['cpdag']
        G_perm = permuted.learn_structure()['cpdag']
        self.assertFalse(np.array_equal(G_perm, G[np.ix_(perm, perm)]))

    def test_collider_rules(self):
        """Every collider rule finds the same blanket membership on this fixture."""
        for rule in ('maxp', 'majority', 'conservative', 'sepset'):
            mb = MarkovBlanket(self.data, collider_rule=rule)
            self.assertEqual(mb.detect_roles(0)['blanket'], [1, 2], rule)
        with self.assertRaises(ValueError):
            MarkovBlanket(self.data, collider_rule='vote')

    def test_compute_mutual_information(self):
        """Test compute_mutual_information method."""
        mi_0_1 = self.mb.compute_mutual_information(0, 1)
        mi_0_4 = self.mb.compute_mutual_information(0, 4)
        self.assertGreater(mi_0_1, mi_0_4)
        self.assertAlmostEqual(mi_0_1, self.mb.compute_mutual_information(1, 0), places=10)
        r = np.corrcoef(self.data['X0'], self.data['X1'])[0, 1]
        self.assertAlmostEqual(mi_0_1, -0.5 * np.log(1 - r ** 2), places=10)

    def test_get_blanket_strength(self):
        """Test get_blanket_strength method."""
        strengths = self.mb.get_blanket_strength(0)
        self.assertEqual(set(strengths.keys()), {1, 2})
        for strength in strengths.values():
            self.assertGreater(strength, 0)

    def test_constructor_with_tensor(self):
        """Tensor input gives the same result as the DataFrame."""
        tensor_data = torch.tensor(self.data.values, dtype=torch.float32)
        mb_tensor = MarkovBlanket(tensor_data)
        self.assertEqual(mb_tensor.var_names, [f'X{i}' for i in range(5)])
        for i in range(5):
            self.assertEqual(mb_tensor.detect_roles(i), self.mb.detect_roles(i))

    def test_out_of_range_index_raises(self):
        """Out-of-range indices are an error, not silent independence."""
        with self.assertRaises(IndexError):
            self.mb._conditional_independence_test(0, 5)
        with self.assertRaises(IndexError):
            self.mb.detect_roles(-1)

    def test_invalid_inputs_raise(self):
        """Non-finite data and invalid parameters are rejected."""
        bad = self.data.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            MarkovBlanket(bad)
        with self.assertRaises(ValueError):
            MarkovBlanket(self.data, alpha=1.5)
        with self.assertRaises(ValueError):
            MarkovBlanket(self.data, max_cond_size=-1)
        with self.assertRaises(TypeError):
            MarkovBlanket([[1.0, 2.0]])

    def test_constant_column_is_isolated(self):
        """A constant column has an empty blanket instead of NaN correlations."""
        data = self.data.copy()
        data['C'] = 3.0
        mb = MarkovBlanket(data)
        self.assertEqual(mb.detect_roles(5)['blanket'], [])
        self.assertEqual(mb.detect_roles(0)['blanket'], [1, 2])

    def test_max_cond_size_zero_keeps_marginal_skeleton(self):
        """With no conditioning, every marginally dependent pair stays adjacent."""
        mb = MarkovBlanket(self.data, max_cond_size=0)
        adj = mb.learn_structure()['adjacency']
        self.assertTrue(adj[0, 3])  # X0 and X3 are marginally dependent
        self.assertFalse(adj[0, 4])


class TestIdentifiableOrientation(unittest.TestCase):
    """A fixture whose every edge direction is identifiable."""

    def test_collider_and_meek_rule_orient_all_edges(self):
        rng = np.random.default_rng(1)
        n = 500
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        c = 0.8 * a + 0.8 * b + 0.6 * rng.normal(size=n)   # a -> c <- b
        d = 0.8 * c + 0.6 * rng.normal(size=n)             # c -> d (Meek R1)
        mb = MarkovBlanket(pd.DataFrame({'a': a, 'b': b, 'c': c, 'd': d}))
        roles = mb.detect_roles(2)
        self.assertEqual(roles['parents'], [0, 1])
        self.assertEqual(roles['children'], [3])
        self.assertEqual(roles['undirected'], [])
        self.assertEqual(mb.detect_roles(0)['spouses'], [1])
        self.assertEqual(mb.detect_roles(3)['parents'], [2])


class TestStatisticalHelpers(unittest.TestCase):
    """Tests for the CI-test and graph helpers."""

    def test_fisher_z_uses_conditioning_degrees_of_freedom(self):
        r, n = 0.3, 50
        expected = 2 * (1 - __import__('scipy').stats.norm.cdf(np.arctanh(r) * np.sqrt(n - 2 - 3)))
        self.assertAlmostEqual(fisher_z_pvalue(r, n, 2), expected, places=10)
        self.assertEqual(fisher_z_pvalue(0.9, 4, 1), 1.0)  # no degrees of freedom left

    def test_partial_correlation_matches_residual_regression(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=(400, 2))
        x = z @ [0.5, -0.4] + rng.normal(size=400)
        y = 0.3 * x + z @ [0.2, 0.6] + rng.normal(size=400)
        values = np.column_stack([x, y, z])
        corr = safe_correlation_matrix(values)
        design = np.column_stack([np.ones(400), z])
        rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
        ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        self.assertAlmostEqual(partial_correlation(corr, 0, 1, [2, 3]),
                               np.corrcoef(rx, ry)[0, 1], places=10)

    def test_meek_rules(self):
        # R1: 0 -> 1 - 2 with 0, 2 non-adjacent orients 1 -> 2.
        G = np.zeros((3, 3), dtype=np.int8)
        G[0, 1] = 1
        G[1, 2] = G[2, 1] = 1
        apply_meek_rules(G)
        self.assertEqual((G[1, 2], G[2, 1]), (1, 0))
        # R2: 0 -> 1 -> 2 with 0 - 2 orients 0 -> 2.
        G = np.zeros((3, 3), dtype=np.int8)
        G[0, 1] = G[1, 2] = 1
        G[0, 2] = G[2, 0] = 1
        apply_meek_rules(G)
        self.assertEqual((G[0, 2], G[2, 0]), (1, 0))
        # R3: 0 - 1 -> 3, 0 - 2 -> 3, 0 - 3, 1 and 2 non-adjacent orients 0 -> 3.
        G = np.zeros((4, 4), dtype=np.int8)
        for a, b in ((0, 1), (0, 2), (0, 3)):
            G[a, b] = G[b, a] = 1
        G[1, 3] = G[2, 3] = 1
        apply_meek_rules(G)
        self.assertEqual((G[0, 3], G[3, 0]), (1, 0))


class TestDynamicMarkovBlanket(unittest.TestCase):
    """Tests for the DynamicMarkovBlanket class."""

    def setUp(self):
        """Set up test cases."""
        # Five time slices of 20 rows drawn independently from the static
        # graph: there is no temporal dependence.
        np.random.seed(42)
        n_time_points = 5
        n_samples_per_time = 20
        n_vars = 5

        data = []
        time_values = []
        for t in range(n_time_points):
            time_data = np.zeros((n_samples_per_time, n_vars))
            time_data[:, 0] = np.random.randn(n_samples_per_time)  # X0
            time_data[:, 4] = np.random.randn(n_samples_per_time)  # X4 (independent)
            time_data[:, 1] = 0.7 * time_data[:, 0] + 0.3 * np.random.randn(n_samples_per_time)
            time_data[:, 2] = 0.6 * time_data[:, 0] + 0.4 * np.random.randn(n_samples_per_time)
            time_data[:, 3] = (0.5 * time_data[:, 1] + 0.5 * time_data[:, 2]
                               + 0.3 * np.random.randn(n_samples_per_time))
            data.append(time_data)
            time_values.extend([t] * n_samples_per_time)

        self.data = pd.DataFrame(np.vstack(data), columns=[f'X{i}' for i in range(n_vars)])
        self.data['time'] = time_values
        self.dmb = DynamicMarkovBlanket(self.data, time_column='time', lag=1)

    def test_detect_dynamic_blanket(self):
        """Test detect_dynamic_blanket method."""
        dynamic_blanket = self.dmb.detect_dynamic_blanket(1)
        self.assertIn('dynamic_components', dynamic_blanket)
        self.assertIn('dynamic_classifications', dynamic_blanket)

        components = dynamic_blanket['dynamic_components']
        self.assertIn('current', components)
        self.assertIn('lag_1', components)

        current = components['current']
        for key in ('parents', 'children', 'spouses', 'undirected'):
            self.assertIn(key, current)

        # X0 - X1 is adjacent but its direction is not identifiable.
        self.assertIn(0, current['undirected'])
        # X1 -> X3 <- X2 is an unshielded collider, so X3 is an oriented child.
        self.assertIn(3, current['children'])
        self.assertEqual(components['lag_1']['undirected'], [])

    def test_lagged_representation_shape(self):
        """The stacked matrix pairs each slice with its predecessor."""
        self.assertEqual(self.dmb.lagged_data.shape, (80, 10))
        self.assertEqual(list(self.dmb.lagged_data.columns[5:7]), ['lag_1_X0', 'lag_1_X1'])

    def test_classify_dynamic_nodes(self):
        """Test classify_dynamic_nodes method."""
        classifications = self.dmb.classify_dynamic_nodes(1)
        self.assertIn('current', classifications)
        self.assertIn('lag_1', classifications)
        current = classifications['current']
        self.assertEqual(current['internal'], [1])
        self.assertIn(0, current['blanket'])
        self.assertIn(3, current['blanket'])
        self.assertIn(4, current['external'])

    def test_constructor_with_tensor(self):
        """Test constructor with tensor input."""
        tensor_data = torch.tensor(self.data.values, dtype=torch.float32)
        dmb_tensor = DynamicMarkovBlanket(tensor_data, time_column=5, lag=1)
        dynamic_blanket = dmb_tensor.detect_dynamic_blanket(1)
        self.assertIn('dynamic_components', dynamic_blanket)
        self.assertIn('dynamic_classifications', dynamic_blanket)

    def test_invalid_time_layout_raises(self):
        """Unequal slices or too few time points are rejected."""
        with self.assertRaises(ValueError):
            DynamicMarkovBlanket(self.data.iloc[:-1], time_column='time', lag=1)
        with self.assertRaises(ValueError):
            DynamicMarkovBlanket(self.data, time_column='time', lag=5)
        with self.assertRaises(ValueError):
            DynamicMarkovBlanket(self.data, time_column='time', lag_conditioning='both')

    def test_lagged_dependence_is_detected(self):
        """A variable driven by another's previous value gets a lag_1 parent."""
        rng = np.random.default_rng(0)
        n = 400
        x = np.zeros(n)
        y = np.zeros(n)
        z = rng.normal(size=n)
        for t in range(1, n):
            x[t] = 0.8 * x[t - 1] + rng.normal()
            y[t] = 0.9 * x[t - 1] + 0.3 * rng.normal()  # y_t depends on x_{t-1}
        dmb = DynamicMarkovBlanket(pd.DataFrame({'x': x, 'y': y, 'z': z}), lag=1)

        lag_y = dmb.detect_dynamic_blanket(1)['dynamic_components']['lag_1']
        self.assertIn(0, lag_y['parents'])
        self.assertNotIn(2, lag_y['parents'])

        lag_x = dmb.detect_dynamic_blanket(0)['dynamic_components']['lag_1']
        self.assertIn(1, lag_x['children'])

    def test_conditioning_on_the_past_removes_indirect_lags(self):
        """y_{t-1} predicts y_t only through x; conditioning on the past drops it."""
        rng = np.random.default_rng(0)
        n = 400
        x = np.zeros(n)
        y = np.zeros(n)
        z = rng.normal(size=n)
        for t in range(1, n):
            x[t] = 0.8 * x[t - 1] + rng.normal()
            y[t] = 0.9 * x[t - 1] + 0.3 * rng.normal()
        frame = pd.DataFrame({'x': x, 'y': y, 'z': z})

        past = DynamicMarkovBlanket(frame, lag=1).detect_dynamic_blanket(1)
        self.assertEqual(past['dynamic_components']['lag_1']['parents'], [0])

        pairwise = DynamicMarkovBlanket(frame, lag=1, lag_conditioning='pairwise')
        self.assertEqual(pairwise.detect_dynamic_blanket(1)['dynamic_components']['lag_1']['parents'],
                         [0, 1])

    def test_multiple_lags_are_reported(self):
        """lag=2 reports lag_1 and lag_2, and finds a two-step effect."""
        rng = np.random.default_rng(5)
        n = 600
        x = rng.normal(size=n)
        y = np.zeros(n)
        for t in range(2, n):
            y[t] = 0.8 * x[t - 2] + 0.5 * rng.normal()
        dmb = DynamicMarkovBlanket(pd.DataFrame({'x': x, 'y': y}), lag=2)
        components = dmb.detect_dynamic_blanket(1)['dynamic_components']
        self.assertEqual(set(components), {'current', 'lag_1', 'lag_2'})
        self.assertIn(0, components['lag_2']['parents'])
        self.assertNotIn(0, components['lag_1']['parents'])

    def test_small_sample_falls_back_to_pairwise(self):
        """Too few rows for full-past conditioning warns and stays usable."""
        rng = np.random.default_rng(2)
        frame = pd.DataFrame(rng.normal(size=(8, 6)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            DynamicMarkovBlanket(frame, lag=1).detect_dynamic_blanket(0)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_current_only_skips_lagged_tests(self):
        components = self.dmb.detect_dynamic_blanket(1, current_only=True)['dynamic_components']
        self.assertEqual(components['lag_1'],
                         {'parents': [], 'children': [], 'spouses': [], 'undirected': []})

    def test_target_is_excluded_from_its_own_lagged_blanket(self):
        """A self-lag stays in lag parents but not in the lagged blanket."""
        rng = np.random.default_rng(0)
        n = 400
        x, y = np.zeros(n), np.zeros(n)
        z = rng.normal(size=n)
        for t in range(1, n):
            x[t] = 0.8 * x[t - 1] + rng.normal()
            y[t] = 0.9 * x[t - 1] + 0.3 * rng.normal()
        dmb = DynamicMarkovBlanket(pd.DataFrame({'x': x, 'y': y, 'z': z}), lag=1)

        detected = dmb.detect_dynamic_blanket(0)
        self.assertIn(0, detected['dynamic_components']['lag_1']['parents'])
        self.assertNotIn(0, detected['dynamic_classifications']['lag_1']['blanket'])

        for split in dmb.classify_dynamic_nodes(0).values():
            self.assertEqual(split['internal'], [0])
            self.assertNotIn(0, split['blanket'])
            internal, blanket, external = (set(split[k])
                                           for k in ('internal', 'blanket', 'external'))
            self.assertTrue(internal.isdisjoint(blanket))
            self.assertTrue(internal.isdisjoint(external))
            self.assertTrue(blanket.isdisjoint(external))
            self.assertEqual(internal | blanket | external, set(range(3)))


if __name__ == '__main__':
    unittest.main()
