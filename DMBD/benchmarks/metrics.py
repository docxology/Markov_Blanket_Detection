"""
Scoring estimated blankets, roles, and lagged parents against known graphs.

All rates are micro-averaged: counts are summed over targets (and replicates)
before dividing, so targets with large blankets weigh more. A rate whose
denominator is zero is reported as ``nan``.
"""

from typing import Dict, Iterable, List, Mapping

import numpy as np

from .synthetic import dag_roles, true_cpdag


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else float('nan')


def f1(precision: float, recall: float) -> float:
    if np.isnan(precision) or np.isnan(recall) or precision + recall == 0:
        return float('nan')
    return 2 * precision * recall / (precision + recall)


class Tally:
    """Accumulates counts across targets and replicates."""

    def __init__(self):
        self.counts: Dict[str, float] = {}

    def add(self, **counts: float) -> None:
        for key, value in counts.items():
            self.counts[key] = self.counts.get(key, 0.0) + value

    def __getitem__(self, key: str) -> float:
        return self.counts.get(key, 0.0)


def score_static(B: np.ndarray, estimates: Mapping[int, Mapping[str, List[int]]],
                 tally: Tally) -> None:
    """Add blanket-membership and orientation counts for one replicate.

    ``estimates[t]`` holds ``parents``, ``children``, ``spouses`` and
    optionally ``undirected`` for target ``t``.
    """
    G = true_cpdag(B)
    for t, est in estimates.items():
        truth = dag_roles(B, t)
        est_blanket = set(est['parents']) | set(est['children']) | set(est['spouses']) \
            | set(est.get('undirected', []))
        true_blanket = set(truth['blanket'])
        tally.add(targets=1,
                  blanket_tp=len(est_blanket & true_blanket),
                  blanket_fp=len(est_blanket - true_blanket),
                  blanket_fn=len(true_blanket - est_blanket),
                  blanket_exact=float(est_blanket == true_blanket))

        labels = {j: 'parent' for j in est['parents']}
        labels.update({j: 'child' for j in est['children']})
        labels.update({j: 'undirected' for j in est.get('undirected', [])})
        for j in truth['parents'] + truth['children']:
            if j not in labels:
                continue
            true_label = 'parent' if j in truth['parents'] else 'child'
            identifiable = not (G[t, j] and G[j, t])
            label = labels[j]
            directed = label in ('parent', 'child')
            tally.add(neighbor_pairs=1,
                      directed_claims=float(directed),
                      reversed_claims=float(directed and label != true_label))
            if identifiable:
                tally.add(identifiable_pairs=1,
                          identifiable_correct=float(label == true_label))
            else:
                tally.add(unidentifiable_pairs=1,
                          unidentifiable_claims=float(directed))


def summarize_static(tally: Tally) -> Dict[str, float]:
    precision = _ratio(tally['blanket_tp'], tally['blanket_tp'] + tally['blanket_fp'])
    recall = _ratio(tally['blanket_tp'], tally['blanket_tp'] + tally['blanket_fn'])
    return {
        'blanket_precision': precision,
        'blanket_recall': recall,
        'blanket_f1': f1(precision, recall),
        'blanket_exact': _ratio(tally['blanket_exact'], tally['targets']),
        'identifiable_orientation_accuracy': _ratio(tally['identifiable_correct'],
                                                    tally['identifiable_pairs']),
        'reversal_rate': _ratio(tally['reversed_claims'], tally['directed_claims']),
        'unidentifiable_overclaim_rate': _ratio(tally['unidentifiable_claims'],
                                                tally['unidentifiable_pairs']),
    }


def score_lagged(A: np.ndarray, lag_parents: Mapping[int, Iterable[int]], tally: Tally) -> None:
    """Add lag-1 parent counts; ``A[i, j] != 0`` means ``j_{t-1} -> i_t``."""
    for i, est in lag_parents.items():
        est = set(est)
        truth = set(int(j) for j in np.flatnonzero(A[i]))
        tally.add(lag_tp=len(est & truth), lag_fp=len(est - truth),
                  lag_fn=len(truth - est), lag_exact=float(est == truth), lag_targets=1)


def summarize_lagged(tally: Tally) -> Dict[str, float]:
    precision = _ratio(tally['lag_tp'], tally['lag_tp'] + tally['lag_fp'])
    recall = _ratio(tally['lag_tp'], tally['lag_tp'] + tally['lag_fn'])
    return {'lag_precision': precision, 'lag_recall': recall,
            'lag_f1': f1(precision, recall),
            'lag_exact': _ratio(tally['lag_exact'], tally['lag_targets'])}
