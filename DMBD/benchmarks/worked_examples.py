"""
Small worked examples with known answers, used in the manuscript and in
``docs/EXAMPLES.md``. Each function is deterministic (fixed seeds) and returns
plain data so the results can be printed, asserted, and serialised.
"""

from typing import Any, Dict

import numpy as np
import pandas as pd

from framework.markov_blanket import DynamicMarkovBlanket, MarkovBlanket

from .synthetic import nonlinear_confounding, sample_sem, sample_var1, sensorimotor_var

ROLE_KEYS = ('parents', 'children', 'spouses', 'undirected')


def _roles(mb: MarkovBlanket, t: int) -> Dict[str, Any]:
    roles = mb.detect_roles(t)
    return {k: [mb.get_var_name(j) for j in roles[k]] for k in ROLE_KEYS}


def three_node_motifs(n: int = 1000, weight: float = 0.8, seed: int = 0) -> Dict[str, Any]:
    """Chain, fork and collider over (A, B, C): what is identifiable about B?"""
    motifs = {
        'chain A -> B -> C': [(1, 0), (2, 1)],
        'fork A <- B -> C': [(0, 1), (2, 1)],
        'collider A -> B <- C': [(1, 0), (1, 2)],
    }
    out = {}
    for k, (name, edges) in enumerate(motifs.items()):
        B = np.zeros((3, 3))
        for child, parent in edges:
            B[child, parent] = weight
        data = pd.DataFrame(sample_sem(B, n, np.random.default_rng([seed, k])),
                            columns=['A', 'B', 'C'])
        mb = MarkovBlanket(data)
        est = mb.estimate_parent_coefficients(1)
        out[name] = {
            'roles_of_B': _roles(mb, 1),
            'blanket_of_A': [mb.get_var_name(j) for j in mb.detect_roles(0)['blanket']],
            'B_parent_coefficients': (
                {t['name']: round(t['coefficient'], 3) for t in est['terms']}
                if est['identified'] else 'not identified'),
        }
    return out


def sensorimotor_loop(T: int = 2000, seed: int = 1) -> Dict[str, Any]:
    """Action-perception loop: is the internal state's lagged blanket {sensory, active}?"""
    A, roles = sensorimotor_var()
    names = ['external', 'sensory', 'internal', 'active']
    X = pd.DataFrame(sample_var1(A, T, np.random.default_rng(seed)), columns=names)
    dmb = DynamicMarkovBlanket(X, lag=1)
    lag_roles, estimated = {}, np.zeros_like(A)
    for i, name in enumerate(names):
        comp = dmb.detect_dynamic_blanket(i)['dynamic_components']['lag_1']
        lag_roles[name] = {k: [names[j] for j in comp[k]] for k in ('parents', 'children', 'spouses')}
        for t in dmb.estimate_lag_coefficients(i)['terms']:
            estimated[i, t['variable']] = t['coefficient']
    internal = lag_roles['internal']
    lag_blanket = sorted(set(internal['parents'] + internal['children'] + internal['spouses'])
                         - {'internal'})
    current = dmb.detect_roles(names.index('internal'))
    return {
        'T': T,
        'true_lag_matrix': A.round(3).tolist(),
        'estimated_lag_matrix': estimated.round(3).tolist(),
        'max_abs_coefficient_error': float(np.abs(estimated - A).max()),
        'lag_roles': lag_roles,
        'internal_lag_blanket': lag_blanket,
        'external_in_internal_lag_blanket': 'external' in lag_blanket,
        'internal_contemporaneous_blanket': [names[j] for j in current['blanket']],
    }


def nonlinear_failure(n: int = 1000, seed: int = 7) -> Dict[str, Any]:
    """X <- Z -> Y through Z**2: the linear test reports a spurious X - Y edge."""
    data = pd.DataFrame(nonlinear_confounding(n, np.random.default_rng(seed)), columns=['X', 'Y', 'Z'])
    mb = MarkovBlanket(data)
    return {
        'n': n,
        'p_value_X_Y_given_Z': mb._ci_pvalue(0, 1, [2]),
        'blanket_of_X': [mb.get_var_name(j) for j in mb.detect_roles(0)['blanket']],
        'spurious_X_Y_edge': bool(mb.learn_structure()['adjacency'][0, 1]),
    }


def all_examples() -> Dict[str, Any]:
    return {
        'three_node_motifs': three_node_motifs(),
        'sensorimotor_loop': sensorimotor_loop(),
        'nonlinear_failure': nonlinear_failure(),
    }


if __name__ == '__main__':
    import json
    print(json.dumps(all_examples(), indent=2))
