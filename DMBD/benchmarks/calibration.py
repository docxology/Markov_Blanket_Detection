"""
Statistical calibration of the conditional-independence tests and the detector.

Every study draws from a generator seeded by a tuple that names the study and
its condition, so each table is reproducible cell by cell.

* :func:`ci_test_size` - rejection rate under ``H0`` for the revised Fisher-z
  test and the legacy residual Pearson test, by sample size and conditioning
  set size.
* :func:`ci_test_robustness` - size under non-Gaussian noise, and the
  rejection rate under nonlinear confounding (where ``H0`` holds but is not
  testable by partial correlation).
* :func:`ci_test_power` - empirical power against the Fisher-z approximation.
* :func:`lag_test_calibration` - false lag-parent rate for independent
  autocorrelated series (pairwise versus past-conditioned tests).
* :func:`structural_null` - false adjacencies per graph when no edges exist.
* :func:`alpha_sweep` - precision/recall trade-off of the detector against
  ``alpha``.
"""

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from scipy import stats

from framework.markov_blanket import (DynamicMarkovBlanket, MarkovBlanket, fisher_z_pvalue,
                                      partial_correlation, safe_correlation_matrix)

from .metrics import Tally, score_static, summarize_static
from .synthetic import NOISE_FAMILIES, nonlinear_confounding, random_dag, sample_sem


def _revised_pvalue(values: np.ndarray, cond: List[int]) -> float:
    corr = safe_correlation_matrix(values)
    return fisher_z_pvalue(partial_correlation(corr, 0, 1, cond), len(values), len(cond))


def _legacy_pvalue(values: np.ndarray, cond: List[int]) -> float:
    """The v0.1 test: Pearson test (n - 2 df) on residuals after regressing on ``cond``."""
    x, y = values[:, 0], values[:, 1]
    if cond:
        design = np.column_stack([np.ones(len(values)), values[:, cond]])
        x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
        y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(stats.pearsonr(x, y)[1])


def _size_row(pvalues: np.ndarray, **labels) -> Dict[str, float]:
    reps = len(pvalues)
    row = dict(labels)
    for alpha in (0.05, 0.01):
        rate = float(np.mean(pvalues <= alpha))
        row[f'size_{alpha}'] = rate
        row[f'size_{alpha}_mcse'] = float(np.sqrt(alpha * (1 - alpha) / reps))
    row['ks_uniform'] = float(stats.kstest(pvalues, 'uniform').statistic)
    row['reps'] = reps
    return row


def ci_test_size(sizes: Iterable[int] = (30, 60, 120, 500),
                 cond_sizes: Iterable[int] = (0, 1, 3, 5, 10, 20),
                 reps: int = 2000) -> pd.DataFrame:
    """Null rejection rates of the revised and legacy tests (independent Gaussians)."""
    rows = []
    for n in sizes:
        for s in cond_sizes:
            if n - s - 3 < 1:
                continue
            rng = np.random.default_rng([101, n, s])
            cond = list(range(2, s + 2))
            revised, legacy = np.empty(reps), np.empty(reps)
            for r in range(reps):
                values = rng.standard_normal((n, s + 2))
                revised[r] = _revised_pvalue(values, cond)
                legacy[r] = _legacy_pvalue(values, cond)
            rows.append(_size_row(revised, n=n, cond_size=s, test='revised'))
            rows.append(_size_row(legacy, n=n, cond_size=s, test='legacy'))
    return pd.DataFrame(rows)


def ci_test_robustness(reps: int = 2000) -> pd.DataFrame:
    """Size under non-Gaussian noise; rejection under nonlinear confounding."""
    rows = []
    n = 100
    for noise in NOISE_FAMILIES:
        for s in (0, 5):
            rng = np.random.default_rng([102, list(NOISE_FAMILIES).index(noise), s])
            cond = list(range(2, s + 2))
            draw = NOISE_FAMILIES[noise]
            pvals = np.array([
                _revised_pvalue(np.column_stack([draw(rng, n) for _ in range(s + 2)]), cond)
                for _ in range(reps)])
            rows.append(_size_row(pvals, scenario=f'independent, {noise} noise', n=n,
                                  cond_size=s))
    for n_conf in (50, 100, 500):
        rng = np.random.default_rng([103, n_conf])
        pvals = np.array([_revised_pvalue(nonlinear_confounding(n_conf, rng), [2])
                          for _ in range(reps // 4)])
        rows.append(_size_row(pvals, scenario='X <- Z -> Y through Z^2, test X _||_ Y | Z',
                              n=n_conf, cond_size=1))
    return pd.DataFrame(rows)


def theoretical_power(rho: float, n: int, cond_size: int, alpha: float = 0.05) -> float:
    """Two-sided power of the Fisher-z test for population partial correlation ``rho``."""
    shift = np.arctanh(rho) * np.sqrt(n - cond_size - 3)
    crit = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(shift - crit) + stats.norm.cdf(-shift - crit))


def ci_test_power(rhos: Iterable[float] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5),
                  sizes: Iterable[int] = (50, 100, 250, 1000), cond_size: int = 2,
                  reps: int = 2000) -> pd.DataFrame:
    """Empirical versus theoretical power at ``alpha = 0.05``."""
    rows = []
    cond = list(range(2, cond_size + 2))
    for n in sizes:
        for k, rho in enumerate(rhos):
            rng = np.random.default_rng([104, n, k])
            cov = np.array([[1.0, rho], [rho, 1.0]])
            hits = 0
            for _ in range(reps):
                pair = rng.multivariate_normal([0.0, 0.0], cov, size=n)
                values = np.column_stack([pair, rng.standard_normal((n, cond_size))])
                hits += _revised_pvalue(values, cond) <= 0.05
            rows.append({'n': n, 'rho': rho, 'cond_size': cond_size,
                         'empirical_power': hits / reps,
                         'mcse': float(np.sqrt(max(hits / reps * (1 - hits / reps), 1e-12) / reps)),
                         'theoretical_power': theoretical_power(rho, n, cond_size)})
    return pd.DataFrame(rows)


def lag_test_calibration(phis: Iterable[float] = (0.0, 0.3, 0.6, 0.9),
                         lengths: Iterable[int] = (100, 500), n_vars: int = 3,
                         reps: int = 200) -> pd.DataFrame:
    """False cross-lag parents for independent AR(1) series (no true cross effects)."""
    rows = []
    for T in lengths:
        for k, phi in enumerate(phis):
            counts = {'pairwise': 0, 'past': 0}
            tests = 0
            for r in range(reps):
                rng = np.random.default_rng([105, T, k, r])
                X = np.zeros((T + 100, n_vars))
                for t in range(1, T + 100):
                    X[t] = phi * X[t - 1] + rng.standard_normal(n_vars)
                frame = pd.DataFrame(X[100:])
                for mode in counts:
                    dmb = DynamicMarkovBlanket(frame, lag=1, lag_conditioning=mode)
                    for i in range(n_vars):
                        parents = dmb._lag_roles(i, 1)['parents']
                        counts[mode] += sum(j != i for j in parents)
                tests += n_vars * (n_vars - 1)
            for mode, count in counts.items():
                rows.append({'T': T, 'phi': phi, 'method': mode, 'false_positive_rate': count / tests,
                             'mcse': float(np.sqrt(0.05 * 0.95 / tests)), 'tests': tests})
    return pd.DataFrame(rows)


def structural_null(alphas: Iterable[float] = (0.001, 0.01, 0.05, 0.1), n_vars: int = 10,
                    n: int = 500, reps: int = 100) -> pd.DataFrame:
    """False adjacencies when every variable is independent."""
    rows = []
    pairs = n_vars * (n_vars - 1) // 2
    for a_idx, alpha in enumerate(alphas):
        false_edges = []
        for r in range(reps):
            X = np.random.default_rng([106, a_idx, r]).standard_normal((n, n_vars))
            adj = MarkovBlanket(X, alpha=alpha).learn_structure()['adjacency']
            false_edges.append(int(adj.sum() // 2))
        rows.append({'alpha': alpha, 'n': n, 'n_vars': n_vars,
                     'false_edges_per_graph': float(np.mean(false_edges)),
                     'false_edge_rate': float(np.mean(false_edges)) / pairs,
                     'graphs_with_any_false_edge': float(np.mean(np.array(false_edges) > 0))})
    return pd.DataFrame(rows)


def alpha_sweep(alphas: Iterable[float] = (0.001, 0.01, 0.05, 0.1),
                sizes: Iterable[int] = (250, 2000), replicates: int = 40,
                n_vars: int = 10, degree: float = 2.0) -> pd.DataFrame:
    """Detector accuracy against ``alpha`` on the static benchmark's graphs."""
    rows = []
    for n in sizes:
        for alpha in alphas:
            tally = Tally()
            for r in range(replicates):
                rng = np.random.default_rng([n, r])      # same graphs as the static benchmark
                B = random_dag(n_vars, degree, rng)
                X = sample_sem(B, n, rng)
                mb = MarkovBlanket(X, alpha=alpha)
                score_static(B, {t: mb.detect_roles(t) for t in range(n_vars)}, tally)
            rows.append({'n': n, 'alpha': alpha, **summarize_static(tally)})
    return pd.DataFrame(rows)


def noise_robustness(n: int = 1000, replicates: int = 40, n_vars: int = 10,
                     degree: float = 2.0) -> pd.DataFrame:
    """Detector accuracy when the linear-Gaussian assumptions are violated."""
    conditions = [(noise, 'linear') for noise in NOISE_FAMILIES] + [('gaussian', 'tanh')]
    rows = []
    for c_idx, (noise, link) in enumerate(conditions):
        tally = Tally()
        for r in range(replicates):
            rng = np.random.default_rng([107, c_idx, r])
            B = random_dag(n_vars, degree, rng)
            X = sample_sem(B, n, rng, noise=noise, link=link)
            mb = MarkovBlanket(X)
            score_static(B, {t: mb.detect_roles(t) for t in range(n_vars)}, tally)
        rows.append({'noise': noise, 'link': link, 'n': n, **summarize_static(tally)})
    return pd.DataFrame(rows)
