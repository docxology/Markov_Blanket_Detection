"""
Synthetic structural models with known graphs and parameters.

Every generator takes an explicit ``numpy.random.Generator`` so results are
reproducible from a seed. Conventions:

* a weight matrix ``B`` has ``B[child, parent] != 0`` for every edge
  ``parent -> child`` (structural equation ``X = B f(X) + E``);
* a lag matrix ``A`` has ``A[i, j] != 0`` when ``j_{t-1}`` drives ``i_t``
  (``x_t = A x_{t-1} + e_t``).

Noise families are scaled to unit variance so that weights mean the same
thing across families. See ``docs/SYNTHETIC_DATA.md`` for a guided tour.
"""

import itertools
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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


#: Unit-variance noise samplers, keyed by family name.
NOISE_FAMILIES: Dict[str, Callable[[np.random.Generator, int], np.ndarray]] = {
    'gaussian': lambda rng, n: rng.standard_normal(n),
    # Student t with 3 degrees of freedom has variance 3.
    't3': lambda rng, n: rng.standard_t(3, size=n) / np.sqrt(3.0),
    # Uniform on [-sqrt(3), sqrt(3)] has variance 1.
    'uniform': lambda rng, n: rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n),
    # Laplace with scale b has variance 2 b^2.
    'laplace': lambda rng, n: rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=n),
}

#: Parent transformations ``f`` in ``X_i = sum_j B[i, j] f(X_j) + E_i``.
LINKS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    'linear': lambda x: x,
    'tanh': np.tanh,          # monotone, saturating
    'quadratic': np.square,   # non-monotone: invisible to correlation if symmetric
}


def sample_sem(B: np.ndarray, n_samples: int, rng: np.random.Generator,
               noise_std: Optional[Sequence[float]] = None, noise: str = 'gaussian',
               link: str = 'linear') -> np.ndarray:
    """Draw rows from ``X_i = sum_j B[i, j] f(X_j) + s_i E_i`` in topological order.

    Args:
        B: Weight matrix (``B[child, parent]``).
        n_samples: Number of rows.
        rng: Random generator.
        noise_std: Per-variable noise scale ``s_i`` (default 1).
        noise: Key of :data:`NOISE_FAMILIES` (unit-variance noise).
        link: Key of :data:`LINKS`, applied to every parent.
    """
    if noise not in NOISE_FAMILIES:
        raise ValueError(f"noise must be one of {sorted(NOISE_FAMILIES)}")
    if link not in LINKS:
        raise ValueError(f"link must be one of {sorted(LINKS)}")
    n_vars = B.shape[0]
    scale = np.ones(n_vars) if noise_std is None else np.asarray(noise_std, dtype=float)
    draw, f = NOISE_FAMILIES[noise], LINKS[link]
    X = np.zeros((n_samples, n_vars))
    for i in topological_order(B):
        X[:, i] = f(X) @ B[i] + scale[i] * draw(rng, n_samples)
    return X


def sample_linear_gaussian(B: np.ndarray, n_samples: int, rng: np.random.Generator,
                           noise_std: Sequence[float] = None) -> np.ndarray:
    """Draw ``n_samples`` rows from ``X = B X + E`` with independent Gaussian noise."""
    return sample_sem(B, n_samples, rng, noise_std=noise_std)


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


def sensorimotor_var(n_vars_per_role: int = 1, self_weight: float = 0.4,
                     coupling: float = 0.5) -> Tuple[np.ndarray, Dict[str, List[int]]]:
    """Lag matrix of an action-perception loop with a known dynamical blanket.

    Four groups of variables, ordered external, sensory, internal, active,
    are coupled in a ring at lag 1::

        external -> sensory -> internal -> active -> external

    Each variable also depends on its own previous value. Internal states
    therefore interact with external states only through sensory and active
    states: across one time step, the lag-1 parents of an internal variable
    are internal and sensory, its lag-1 children are active, and those
    children's other drivers are active. External states lie outside that
    blanket. The spectral radius of the ring is ``self_weight + coupling``,
    which must stay below 1. This is the sparse-coupling picture of a Markov
    blanket used in the free-energy literature, realised as a linear VAR(1).

    Returns:
        ``(A, roles)`` with ``roles`` mapping each group name to its indices.
    """
    k = n_vars_per_role
    names = ('external', 'sensory', 'internal', 'active')
    roles = {name: list(range(g * k, (g + 1) * k)) for g, name in enumerate(names)}
    A = np.eye(4 * k) * self_weight
    for src, dst in (('external', 'sensory'), ('sensory', 'internal'),
                     ('internal', 'active'), ('active', 'external')):
        for i in roles[dst]:
            for j in roles[src]:
                A[i, j] = coupling / k
    radius = max(abs(np.linalg.eigvals(A)))
    if radius >= 1.0:
        raise ValueError("coupling and self_weight give an unstable VAR(1)")
    return A, roles


def nonlinear_confounding(n_samples: int, rng: np.random.Generator,
                          noise_scale: float = 0.5) -> np.ndarray:
    """Columns ``(X, Y, Z)`` with ``X <- Z -> Y`` through ``Z**2``.

    ``X`` and ``Y`` are independent given ``Z`` but not given any *linear*
    function of ``Z``: ``Z**2`` is uncorrelated with ``Z`` for symmetric ``Z``,
    so partial correlation leaves the shared ``Z**2`` component in both
    residuals. Used to show the linear-Gaussian test's failure mode.
    """
    z = rng.standard_normal(n_samples)
    x = z ** 2 + noise_scale * rng.standard_normal(n_samples)
    y = z ** 2 + noise_scale * rng.standard_normal(n_samples)
    return np.column_stack([x, y, z])
