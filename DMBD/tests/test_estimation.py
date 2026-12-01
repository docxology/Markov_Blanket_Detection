"""
Tests for coefficient estimation and the extended synthetic generators.
"""

import unittest

import numpy as np
import pandas as pd

from benchmarks.synthetic import (LINKS, NOISE_FAMILIES, nonlinear_confounding, sample_sem,
                                  sample_var1, sensorimotor_var)
from framework.estimation import ols_with_inference
from framework.markov_blanket import DynamicMarkovBlanket, MarkovBlanket


class TestOLS(unittest.TestCase):

    def test_matches_closed_form(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 2))
        y = 1.0 + X @ [0.5, -0.25] + rng.normal(size=300)
        fit = ols_with_inference(y, X)
        design = np.column_stack([np.ones(300), X])
        beta = np.linalg.solve(design.T @ design, design.T @ y)
        resid = y - design @ beta
        se = np.sqrt(np.diag(resid @ resid / 297 * np.linalg.inv(design.T @ design)))
        np.testing.assert_allclose(fit['coefficients'], beta[1:], rtol=1e-10)
        np.testing.assert_allclose(fit['std_errors'], se[1:], rtol=1e-8)
        self.assertEqual(fit['df'], 297)
        self.assertTrue(np.all(fit['ci_low'] < fit['coefficients']))

    def test_no_predictors_and_no_dof(self):
        fit = ols_with_inference(np.arange(5.0), np.empty((5, 0)))
        self.assertEqual(len(fit['coefficients']), 0)
        self.assertAlmostEqual(fit['intercept'], 2.0)
        fit = ols_with_inference(np.arange(2.0), np.arange(2.0).reshape(2, 1))
        self.assertTrue(np.isnan(fit['std_errors'][0]))

    def test_interval_coverage_is_nominal(self):
        """Without selection, 95% intervals cover the true slope about 95% of the time."""
        rng = np.random.default_rng(1)
        hits = 0
        for _ in range(400):
            x = rng.normal(size=50)
            y = 0.3 * x + rng.normal(size=50)
            fit = ols_with_inference(y, x.reshape(-1, 1))
            hits += fit['ci_low'][0] <= 0.3 <= fit['ci_high'][0]
        self.assertGreater(hits / 400, 0.92)
        self.assertLess(hits / 400, 0.98)


class TestStructuralCoefficients(unittest.TestCase):

    def test_identified_target_recovers_weights(self):
        B = np.zeros((4, 4))
        B[2, 0], B[2, 1], B[3, 2] = 0.8, -0.6, 0.7   # a -> c <- b, c -> d
        data = pd.DataFrame(sample_sem(B, 2000, np.random.default_rng(2)), columns=list('abcd'))
        mb = MarkovBlanket(data)
        est = mb.estimate_parent_coefficients(2)
        self.assertTrue(est['identified'])
        coef = {row['name']: row['coefficient'] for row in est['terms']}
        self.assertAlmostEqual(coef['a'], 0.8, delta=0.06)
        self.assertAlmostEqual(coef['b'], -0.6, delta=0.06)
        for row in est['terms']:
            self.assertLess(row['ci_low'], row['coefficient'])
            self.assertGreater(row['ci_high'], row['coefficient'])

    def test_undirected_neighbour_is_not_identified(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=1000)
        y = x + rng.normal(size=1000)
        z = y + rng.normal(size=1000)          # chain: every edge undirected
        est = MarkovBlanket(pd.DataFrame({'x': x, 'y': y, 'z': z})).estimate_parent_coefficients(1)
        self.assertFalse(est['identified'])
        self.assertEqual(est['terms'], [])
        self.assertIn('not identified', est['reason'])


class TestLagCoefficients(unittest.TestCase):

    def setUp(self):
        A, self.roles = sensorimotor_var()
        self.A = A
        X = sample_var1(A, 3000, np.random.default_rng(4))
        self.dmb = DynamicMarkovBlanket(
            pd.DataFrame(X, columns=['external', 'sensory', 'internal', 'active']), lag=1)

    def test_detected_terms_recover_the_loop(self):
        est = self.dmb.estimate_lag_coefficients(2)
        coef = {row['variable']: row['coefficient'] for row in est['terms']}
        self.assertEqual(set(coef), {1, 2})
        self.assertAlmostEqual(coef[1], self.A[2, 1], delta=0.05)
        self.assertAlmostEqual(coef[2], self.A[2, 2], delta=0.05)

    def test_all_terms_and_validation(self):
        est = self.dmb.estimate_lag_coefficients(2, terms='all')
        self.assertEqual(len(est['terms']), 4)
        self.assertEqual(est['terms'][0]['name'], 'lag_1_external')
        with self.assertRaises(ValueError):
            self.dmb.estimate_lag_coefficients(2, terms='some')


class TestSyntheticGenerators(unittest.TestCase):

    def test_noise_families_have_unit_variance(self):
        rng = np.random.default_rng(5)
        for name, draw in NOISE_FAMILIES.items():
            self.assertAlmostEqual(draw(rng, 200000).var(), 1.0, delta=0.05, msg=name)

    def test_sem_links_and_validation(self):
        B = np.zeros((2, 2))
        B[1, 0] = 1.0
        for link in LINKS:
            X = sample_sem(B, 500, np.random.default_rng(6), link=link)
            self.assertEqual(X.shape, (500, 2))
        with self.assertRaises(ValueError):
            sample_sem(B, 10, np.random.default_rng(0), noise='cauchy')
        with self.assertRaises(ValueError):
            sample_sem(B, 10, np.random.default_rng(0), link='cubic')

    def test_sensorimotor_blanket(self):
        """Internal states' lag-1 blanket is sensory, active (and themselves)."""
        A, roles = sensorimotor_var()
        self.assertLess(max(abs(np.linalg.eigvals(A))), 1.0)
        X = sample_var1(A, 2000, np.random.default_rng(1))
        dmb = DynamicMarkovBlanket(pd.DataFrame(X), lag=1)
        lag = dmb.detect_dynamic_blanket(roles['internal'][0])['dynamic_components']['lag_1']
        members = set(lag['parents']) | set(lag['children']) | set(lag['spouses'])
        self.assertEqual(members, set(roles['sensory'] + roles['internal'] + roles['active']))
        self.assertNotIn(roles['external'][0], members)
        with self.assertRaises(ValueError):
            sensorimotor_var(self_weight=0.6, coupling=0.6)

    def test_nonlinear_confounding_fools_the_linear_test(self):
        """X _||_ Y | Z holds, but partial correlation keeps an X - Y edge."""
        data = nonlinear_confounding(1000, np.random.default_rng(7))
        mb = MarkovBlanket(data)
        self.assertIn(1, mb.detect_roles(0)['blanket'])


if __name__ == '__main__':
    unittest.main()
