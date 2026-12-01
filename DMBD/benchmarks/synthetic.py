"""
Synthetic linear-Gaussian models with known graphs, for benchmarking.

Conventions: a weight matrix ``B`` has ``B[child, parent] != 0`` for every edge
``parent -> child``; a lag matrix ``A`` has ``A[i, j] != 0`` when ``j_{t-1}``
drives ``i_t``.
"""

import itertools
from typing import Dict, List, Sequence

import numpy as np

from framework.markov_blanket import apply_meek_rules


def random_dag(n_vars: int, expected_degree: float, rng: np.random.Generator,
               weight_range: Sequence[float] = (0.5, 1.0)) -> np.ndarray:
    """Erdős-Rényi DAG with random signed weights, in a random variable order.

    Each of the ``n_vars * (n_vars - 1) / 2`` forward pairs of a random causal
    order is an edge with probability ``expected_degree / (n_vars - 1)``;
    weights are uniform in ``weight_range`` with a random sign.
    """
    order = rng.permutation(n_vars)
    prob = min(1.0, expected_degree / max(1, n_vars - 1))
    B = np.zeros((n_vars, n_vars))
    for a, b in itertools.combinations(range(n_vars), 2):
        if rng.random() < prob:
            parent, child = order[a], order[b]
            B[child, parent] = rng.uniform(*weight_range) * rng.choice([-1.0, 1.0])
    return B


def topological_order(B: np.ndarray) -> List[int]:
    """Topological order of the DAG encoded by ``B``."""
    n_vars = B.shape[0]
    remaining = set(range(n_vars))
    order: List[int] = []
    while remaining:
        ready = sorted(i for i in remaining
                       if not any(B[i, j] != 0 for j in remaining if j != i))
        if not ready:
            raise ValueError("weight matrix contains a cycle")
        order.extend(ready)
        remaining.difference_update(ready)
    return order


def sample_linear_gaussian(B: np.ndarray, n_samples: int, rng: np.random.Generator,
                           noise_std: Sequence[float] = None) -> np.ndarray:
    """Draw ``n_samples`` rows from ``X = B X + E`` with independent Gaussian noise."""
    n_vars = B.shape[0]
    noise = np.ones(n_vars) if noise_std is None else np.asarray(noise_std, dtype=float)
    X = np.zeros((n_samples, n_vars))
    for i in topological_order(B):
        X[:, i] = X @ B[i] + noise[i] * rng.standard_normal(n_samples)
    return X


def population_correlation(B: np.ndarray, noise_std: Sequence[float]) -> np.ndarray:
    """Implied correlation matrix of ``X = B X + E``."""
    A = np.linalg.inv(np.eye(B.shape[0]) - B)
    cov = A @ np.diag(np.asarray(noise_std, dtype=float) ** 2) @ A.T
    scale = np.sqrt(np.diag(cov))
    return cov / np.outer(scale, scale)


def true_cpdag(B: np.ndarray) -> np.ndarray:
    """CPDAG (mark matrix, as in ``framework.markov_blanket``) of the DAG ``B``."""
    parent_of = (B.T != 0)                      # parent_of[j, i]: j -> i
    adj = parent_of | parent_of.T
    G = adj.astype(np.int8)
    n_vars = B.shape[0]
    for k in range(n_vars):
        for i, j in itertools.combinations(np.flatnonzero(adj[k]), 2):
            if not adj[i, j] and parent_of[i, k] and parent_of[j, k]:
                G[k, i] = 0
                G[k, j] = 0
    return apply_meek_rules(G)


def dag_roles(B: np.ndarray, target: int) -> Dict[str, List[int]]:
    """Parents, children, spouses, and blanket of ``target`` in the DAG ``B``."""
    parents = sorted(int(j) for j in np.flatnonzero(B[target]))
    children = sorted(int(i) for i in np.flatnonzero(B[:, target]))
    spouses = sorted({int(j) for c in children for j in np.flatnonzero(B[c])
                      if j != target and j not in parents and j not in children})
    return {'parents': parents, 'children': children, 'spouses': spouses,
            'blanket': sorted(set(parents) | set(children) | set(spouses))}


def random_var1(n_vars: int, rng: np.random.Generator, cross_prob: float = 0.25,
                self_range: Sequence[float] = (0.2, 0.5),
                cross_range: Sequence[float] = (0.3, 0.6),
                max_radius: float = 0.9) -> np.ndarray:
    """Sparse stable VAR(1) lag matrix with self-loops and random cross effects."""
    A = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        A[i, i] = rng.uniform(*self_range)
        for j in range(n_vars):
            if i != j and rng.random() < cross_prob:
                A[i, j] = rng.uniform(*cross_range) * rng.choice([-1.0, 1.0])
    radius = max(abs(np.linalg.eigvals(A)))
    if radius >= max_radius:
        A *= max_radius / radius
    return A


def sample_var1(A: np.ndarray, n_steps: int, rng: np.random.Generator,
                burn_in: int = 200) -> np.ndarray:
    """Simulate ``x_t = A x_{t-1} + e_t`` with unit Gaussian noise; drop a burn-in."""
    n_vars = A.shape[0]
    X = np.zeros((n_steps + burn_in, n_vars))
    for t in range(1, n_steps + burn_in):
        X[t] = A @ X[t - 1] + rng.standard_normal(n_vars)
    return X[burn_in:]
