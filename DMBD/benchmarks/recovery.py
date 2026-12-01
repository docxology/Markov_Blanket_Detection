"""
Parameter recovery: how well detected structure supports coefficient estimates.

* :func:`static_recovery` - structural coefficients ``B[i, parents]`` from
  :meth:`MarkovBlanket.estimate_parent_coefficients` on the static benchmark's
  graphs, against an oracle that regresses on the true parents.
* :func:`lag_recovery` - VAR(1) coefficients from
  :meth:`DynamicMarkovBlanket.estimate_lag_coefficients` with detected lag
  parents, against the unrestricted VAR regression.

Errors are measured on the full coefficient row: a parent that is missed
counts as an estimate of 0, and a false parent's true value is 0.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from framework.estimation import ols_with_inference
from framework.markov_blanket import DynamicMarkovBlanket, MarkovBlanket

from .synthetic import random_dag, random_var1, sample_sem, sample_var1


def _row_errors(true_row: np.ndarray, est: Dict[int, float]) -> List[float]:
    support = set(np.flatnonzero(true_row)) | set(est)
    return [est.get(j, 0.0) - true_row[j] for j in support]


def static_recovery(sizes=(100, 250, 500, 1000, 2000), replicates: int = 40,
                    n_vars: int = 10, degree: float = 2.0) -> pd.DataFrame:
    """Coefficient recovery on the static benchmark's graphs (same seeds)."""
    rows = []
    for n in sizes:
        counts = dict(nodes=0, identified=0, correct=0, covered=0, terms=0,
                      oracle_covered=0, oracle_terms=0)
        errors, correct_errors, oracle_errors = [], [], []
        for r in range(replicates):
            rng = np.random.default_rng([n, r])
            B = random_dag(n_vars, degree, rng)
            X = sample_sem(B, n, rng)
            mb = MarkovBlanket(X)
            for i in range(n_vars):
                true_parents = sorted(int(j) for j in np.flatnonzero(B[i]))
                counts['nodes'] += 1
                oracle = ols_with_inference(X[:, i], X[:, true_parents])
                for k, j in enumerate(true_parents):
                    counts['oracle_terms'] += 1
                    counts['oracle_covered'] += oracle['ci_low'][k] <= B[i, j] <= oracle['ci_high'][k]
                oracle_errors += [oracle['coefficients'][k] - B[i, j]
                                  for k, j in enumerate(true_parents)]
                est = mb.estimate_parent_coefficients(i)
                if not est['identified']:
                    continue
                counts['identified'] += 1
                coef = {t['variable']: t['coefficient'] for t in est['terms']}
                errors += _row_errors(B[i], coef)
                if est['parents'] == true_parents:
                    counts['correct'] += 1
                    for t in est['terms']:
                        counts['terms'] += 1
                        counts['covered'] += t['ci_low'] <= B[i, t['variable']] <= t['ci_high']
                        correct_errors.append(t['coefficient'] - B[i, t['variable']])
        rows.append({
            'n': n,
            'identified_rate': counts['identified'] / counts['nodes'],
            'correct_parent_set_rate': counts['correct'] / max(counts['identified'], 1),
            'rmse_identified': float(np.sqrt(np.mean(np.square(errors)))) if errors else float('nan'),
            'rmse_correct_sets': (float(np.sqrt(np.mean(np.square(correct_errors))))
                                  if correct_errors else float('nan')),
            'bias_correct_sets': float(np.mean(correct_errors)) if correct_errors else float('nan'),
            'coverage_correct_sets': counts['covered'] / max(counts['terms'], 1),
            'rmse_oracle': float(np.sqrt(np.mean(np.square(oracle_errors)))),
            'coverage_oracle': counts['oracle_covered'] / max(counts['oracle_terms'], 1),
        })
    return pd.DataFrame(rows)


def lag_recovery(lengths=(100, 250, 500, 1000, 2000), replicates: int = 40,
                 n_vars: int = 5) -> pd.DataFrame:
    """VAR(1) coefficient recovery on the lagged benchmark's models (same seeds)."""
    rows = []
    for T in lengths:
        stats = {mode: dict(errors=[], covered=0, terms=0, true_covered=0, true_terms=0)
                 for mode in ('detected', 'all')}
        for r in range(replicates):
            rng = np.random.default_rng([T, r, 1])
            A = random_var1(n_vars, rng)
            dmb = DynamicMarkovBlanket(pd.DataFrame(sample_var1(A, T, rng)), lag=1)
            for i in range(n_vars):
                for mode, s in stats.items():
                    est = dmb.estimate_lag_coefficients(i, terms=mode)
                    coef = {t['variable']: t['coefficient'] for t in est['terms']}
                    s['errors'] += _row_errors(A[i], coef)
                    for t in est['terms']:
                        hit = t['ci_low'] <= A[i, t['variable']] <= t['ci_high']
                        s['terms'] += 1
                        s['covered'] += hit
                        if A[i, t['variable']] != 0:
                            s['true_terms'] += 1
                            s['true_covered'] += hit
        for mode, s in stats.items():
            rows.append({
                'T': T, 'terms': mode,
                'rmse': float(np.sqrt(np.mean(np.square(s['errors'])))),
                'coverage_all_terms': s['covered'] / max(s['terms'], 1),
                'coverage_true_terms': s['true_covered'] / max(s['true_terms'], 1),
                'terms_per_row': s['terms'] / (replicates * n_vars),
            })
    return pd.DataFrame(rows)
