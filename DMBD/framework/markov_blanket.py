"""
Markov blanket detection for static and time-indexed numerical data.

Static detection
----------------
:class:`MarkovBlanket` learns a graph over all columns with a constraint-based
procedure and reads each target's blanket off that graph:

1. **Conditional-independence (CI) test.** Gaussian partial correlation with
   Fisher's z-transform, ``z = atanh(r) * sqrt(n - |S| - 3)`` (Fisher 1921),
   computed from the inverse of the correlation sub-matrix. This is the test
   used by the PC algorithm for linear-Gaussian data (Kalisch & Bühlmann 2007).
2. **Skeleton.** The order-independent *PC-stable* adjacency search (Colombo &
   Maathuis 2014): an edge ``i - j`` is removed as soon as some conditioning set
   ``S`` drawn from the current neighbours of ``i`` or ``j`` renders them
   independent, and ``S`` is stored as their separating set.
3. **Orientation.** Each unshielded triple ``i - k - j`` is classified as a
   collider ``i -> k <- j`` when ``k`` is absent from the separating set of
   ``i`` and ``j`` (Verma & Pearl 1990). Which separating set to consult is
   set by ``collider_rule``: ``'maxp'`` (default) re-tests every subset of the
   final neighbourhoods of ``i`` and ``j`` and uses the one with the largest
   p-value (Ramsey 2016); ``'majority'`` orients a collider when ``k`` is in
   fewer than half of the separating subsets (Colombo & Maathuis 2014);
   ``'conservative'`` orients only when ``k`` is in none of them (Ramsey,
   Zhang & Spirtes 2006); ``'sepset'`` uses the first set found by the
   skeleton search (classic PC, order-dependent). Meek's rules R1-R3
   (Meek 1995) then propagate orientations. Conflicting collider proposals
   leave the edge undirected and are recorded.

The result is an estimate of the CPDAG (the Markov equivalence class).
Observational data identify the blanket *membership* of a target (its
neighbours plus the other parents of its children) but, in general, not the
direction of every edge. Edges whose direction is not identified are reported
as ``undirected`` rather than being guessed as parents or children.

Dynamic detection
-----------------
:class:`DynamicMarkovBlanket` additionally stacks each time slice with its
``lag`` predecessors. Lagged edges are oriented by temporal precedence. By
default (``lag_conditioning='past'``) each lagged test conditions on every
other lagged column, i.e. a Granger-style test of whether ``x_{t-k}`` carries
information about ``y_t`` beyond the rest of the observed past (Granger 1969).
``lag_conditioning='pairwise'`` reproduces unconditioned pairwise tests.

All tests assume approximately linear-Gaussian dependence, exchangeable rows
within each analysis, causal sufficiency, and faithfulness. None of these is
checked by the code.
"""

import itertools
import warnings
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy import stats

DataLike = Union[pd.DataFrame, torch.Tensor, np.ndarray]

#: Role keys reported for every time key by the detectors.
ROLE_KEYS = ('parents', 'children', 'spouses', 'undirected')

#: Supported rules for classifying unshielded triples as colliders.
COLLIDER_RULES = ('maxp', 'majority', 'conservative', 'sepset')


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def _as_frame(data: DataLike) -> Tuple[pd.DataFrame, torch.Tensor]:
    """Return ``(DataFrame, float32 tensor)`` views of ``data``."""
    if isinstance(data, torch.Tensor):
        return pd.DataFrame(data.detach().cpu().numpy()), data
    if isinstance(data, np.ndarray):
        data = pd.DataFrame(data)
    if isinstance(data, pd.DataFrame):
        # ascontiguousarray: column-permuted frames can yield negative strides,
        # which torch.tensor rejects.
        values = np.ascontiguousarray(data.to_numpy(dtype=float))
        return data, torch.tensor(values, dtype=torch.float32)
    raise TypeError("data must be a pandas DataFrame, NumPy array, or PyTorch tensor")


def safe_correlation_matrix(values: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix that tolerates constant columns.

    A constant column carries no information about any other column, so its
    off-diagonal correlations are set to zero instead of NaN.

    Raises:
        ValueError: If ``values`` is not two-dimensional or is not finite.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("expected a two-dimensional array of observations")
    if not np.all(np.isfinite(values)):
        raise ValueError("data contain NaN or infinite values; impute or drop them first")
    n_vars = values.shape[1]
    if values.shape[0] < 2:
        return np.eye(n_vars)
    centred = values - values.mean(axis=0)
    scale = np.sqrt((centred ** 2).sum(axis=0))
    constant = scale <= 1e-12 * max(1.0, float(np.abs(values).max()))
    scale[constant] = 1.0
    standardised = centred / scale
    corr = standardised.T @ standardised
    corr[constant, :] = 0.0
    corr[:, constant] = 0.0
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def partial_correlation(corr: np.ndarray, i: int, j: int,
                        cond: Sequence[int] = ()) -> float:
    """Partial correlation of ``i`` and ``j`` given ``cond`` from a correlation matrix.

    Computed from the (pseudo-)inverse of the correlation sub-matrix over
    ``[i, j, *cond]``: ``r = -P[0, 1] / sqrt(P[0, 0] * P[1, 1])``.
    """
    if len(cond) == 0:
        return float(corr[i, j])
    idx = [i, j, *cond]
    precision = np.linalg.pinv(corr[np.ix_(idx, idx)], hermitian=True)
    denom = precision[0, 0] * precision[1, 1]
    if not np.isfinite(denom) or denom <= 0:
        return 0.0
    return float(np.clip(-precision[0, 1] / np.sqrt(denom), -1.0, 1.0))


def fisher_z_pvalue(r: float, n_samples: int, n_cond: int) -> float:
    """Two-sided p-value for ``H0: rho = 0`` via Fisher's z-transform.

    Uses ``n_samples - n_cond - 3`` degrees of freedom. When fewer than one
    degree of freedom remains, the data carry no evidence against
    independence and ``1.0`` is returned.
    """
    dof = n_samples - n_cond - 3
    if dof < 1 or not np.isfinite(r):
        return 1.0
    r = float(np.clip(r, -1.0 + 1e-12, 1.0 - 1e-12))
    z = np.arctanh(r) * np.sqrt(dof)
    return float(2.0 * stats.norm.sf(abs(z)))


# ---------------------------------------------------------------------------
# Graph helpers (CPDAG encoded as a 0/1 mark matrix)
# ---------------------------------------------------------------------------
# G[i, j] == 1 and G[j, i] == 0  ->  i -> j
# G[i, j] == 1 and G[j, i] == 1  ->  i - j (undirected)
# G[i, j] == 0 and G[j, i] == 0  ->  not adjacent

def _directed(G: np.ndarray, a: int, b: int) -> bool:
    return bool(G[a, b] and not G[b, a])


def _undirected(G: np.ndarray, a: int, b: int) -> bool:
    return bool(G[a, b] and G[b, a])


def _adjacent(G: np.ndarray, a: int, b: int) -> bool:
    return bool(G[a, b] or G[b, a])


def apply_meek_rules(G: np.ndarray) -> np.ndarray:
    """Apply Meek's orientation rules R1-R3 until no edge changes (in place)."""
    p = G.shape[0]
    changed = True
    while changed:
        changed = False
        for a, b in itertools.permutations(range(p), 2):
            if not _undirected(G, a, b):
                continue
            others = [c for c in range(p) if c not in (a, b)]
            # R1: c -> a - b, c and b non-adjacent  =>  a -> b
            orient = any(_directed(G, c, a) and not _adjacent(G, c, b) for c in others)
            # R2: a -> c -> b and a - b  =>  a -> b
            orient = orient or any(_directed(G, a, c) and _directed(G, c, b) for c in others)
            # R3: a - c -> b, a - d -> b, c and d non-adjacent  =>  a -> b
            if not orient:
                mids = [c for c in others if _undirected(G, a, c) and _directed(G, c, b)]
                orient = any(not _adjacent(G, c, d)
                             for c, d in itertools.combinations(mids, 2))
            if orient:
                G[b, a] = 0
                changed = True
    return G


# ---------------------------------------------------------------------------
# Static detector
# ---------------------------------------------------------------------------

class MarkovBlanket:
    """
    Detect Markov blankets in numerical data.

    In a directed acyclic graph the Markov blanket of a node consists of its
    parents, its children, and the other parents of its children (spouses);
    conditioning on it renders the node independent of every other variable
    (Pearl 1988). This class estimates that blanket from data as described in
    the module docstring.

    Args:
        data: Observations with one row per sample and one column per variable.
        alpha: Significance level for each conditional-independence test.
        max_cond_size: Largest conditioning set tried by the skeleton search.
            ``None`` lets the search grow until no larger set is available,
            capped at ``n_samples - 4`` so every test keeps at least one degree
            of freedom. Lower it to bound run time on dense graphs.
        collider_rule: How unshielded triples are classified; one of
            ``'maxp'`` (default), ``'majority'``, ``'conservative'`` or
            ``'sepset'`` (see the module docstring).
    """

    def __init__(self, data: DataLike, alpha: float = 0.05,
                 max_cond_size: Optional[int] = None,
                 collider_rule: str = 'maxp'):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if max_cond_size is not None and max_cond_size < 0:
            raise ValueError("max_cond_size must be non-negative or None")
        if collider_rule not in COLLIDER_RULES:
            raise ValueError(f"collider_rule must be one of {COLLIDER_RULES}")
        self.alpha = alpha
        self.max_cond_size = max_cond_size
        self.collider_rule = collider_rule
        self.data, self.tensor_data = _as_frame(data)
        values = self.data.to_numpy(dtype=float)
        self.n_samples, self.n_vars = values.shape
        self.corr_matrix = safe_correlation_matrix(values)

        if isinstance(data, pd.DataFrame):
            self.var_names = list(data.columns)
        else:
            self.var_names = [f'X{i}' for i in range(self.n_vars)]

        self.n_ci_tests = 0
        self._structure: Optional[Dict[str, Any]] = None

    # -- conditional independence -------------------------------------------------

    def _check_index(self, idx: int) -> None:
        if not 0 <= idx < self.n_vars:
            raise IndexError(
                f"variable index {idx} is out of range for {self.n_vars} variables")

    def _ci_pvalue(self, x_idx: int, y_idx: int,
                   z_indices: Optional[Iterable[int]] = None) -> float:
        """P-value of the partial-correlation test of ``x _||_ y | z``."""
        cond = [] if z_indices is None else [int(z) for z in z_indices]
        for idx in (x_idx, y_idx, *cond):
            self._check_index(idx)
        self.n_ci_tests += 1
        r = partial_correlation(self.corr_matrix, x_idx, y_idx, cond)
        return fisher_z_pvalue(r, self.n_samples, len(cond))

    def _conditional_independence_test(self, x_idx: int, y_idx: int,
                                       z_indices: Optional[List[int]] = None
                                       ) -> Tuple[float, bool]:
        """
        Test whether two variables are conditionally independent.

        Args:
            x_idx: Index of the first variable.
            y_idx: Index of the second variable.
            z_indices: Indices of the conditioning variables (may be empty).

        Returns:
            ``(p_value, is_independent)``; independence means the test fails
            to reject ``H0: partial correlation = 0`` at level ``alpha``.

        Raises:
            IndexError: If any index is outside ``range(n_vars)``.
        """
        p_val = self._ci_pvalue(x_idx, y_idx, z_indices)
        return p_val, p_val > self.alpha

    # -- structure learning --------------------------------------------------------

    def _max_order(self) -> int:
        cap = self.n_vars - 2
        if self.max_cond_size is not None:
            cap = min(cap, self.max_cond_size)
        return max(0, min(cap, self.n_samples - 4))

    def _learn_skeleton(self) -> Tuple[np.ndarray, Dict[FrozenSet[int], FrozenSet[int]]]:
        """PC-stable adjacency search; returns adjacency and separating sets."""
        p = self.n_vars
        adj = np.ones((p, p), dtype=bool)
        np.fill_diagonal(adj, False)
        sepsets: Dict[FrozenSet[int], FrozenSet[int]] = {}
        max_order = self._max_order()

        order = 0
        while order <= max_order:
            # PC-stable: neighbourhoods are frozen at the start of each level so
            # the result does not depend on the order in which pairs are tested.
            frozen = [np.flatnonzero(adj[i]) for i in range(p)]
            testable = False
            for i, j in itertools.combinations(range(p), 2):
                if not adj[i, j]:
                    continue
                removed = False
                for x, y in ((i, j), (j, i)):
                    candidates = [int(k) for k in frozen[x] if k != y]
                    if len(candidates) < order:
                        continue
                    testable = True
                    for cond in itertools.combinations(candidates, order):
                        if self._ci_pvalue(x, y, cond) > self.alpha:
                            adj[i, j] = adj[j, i] = False
                            sepsets[frozenset((i, j))] = frozenset(cond)
                            removed = True
                            break
                    if removed:
                        break
            if not testable:
                break
            order += 1
        return adj, sepsets

    def _separating_sets(self, adj: np.ndarray, i: int, j: int
                         ) -> List[Tuple[FrozenSet[int], float]]:
        """Every subset of the final neighbourhoods of ``i`` or ``j`` that separates them.

        Returns ``(subset, p_value)`` pairs for subsets up to the search's
        maximum order whose test fails to reject independence.
        """
        found: Dict[FrozenSet[int], float] = {}
        max_order = self._max_order()
        for x, y in ((i, j), (j, i)):
            pool = [int(k) for k in np.flatnonzero(adj[x]) if k != y]
            for order in range(min(len(pool), max_order) + 1):
                for cond in itertools.combinations(pool, order):
                    key = frozenset(cond)
                    if key in found:
                        continue
                    p_val = self._ci_pvalue(i, j, cond)
                    if p_val > self.alpha:
                        found[key] = p_val
        return sorted(found.items(), key=lambda item: (-item[1], sorted(item[0])))

    def _is_collider(self, adj: np.ndarray,
                     sepsets: Dict[FrozenSet[int], FrozenSet[int]],
                     i: int, k: int, j: int) -> Optional[bool]:
        """Classify the unshielded triple ``i - k - j``; ``None`` means ambiguous."""
        recorded = sepsets.get(frozenset((i, j)), frozenset())
        if self.collider_rule == 'sepset':
            return k not in recorded
        candidates = self._separating_sets(adj, i, j)
        if not candidates:
            # Re-testing found no separating set among the final neighbours
            # (possible after other edges were removed); fall back to the set
            # recorded by the skeleton search.
            return k not in recorded
        if self.collider_rule == 'maxp':
            return k not in candidates[0][0]
        share = sum(k in cond for cond, _ in candidates) / len(candidates)
        if self.collider_rule == 'majority':
            return None if share == 0.5 else share < 0.5
        # conservative
        if share == 0.0:
            return True
        if share == 1.0:
            return False
        return None

    def _orient(self, adj: np.ndarray,
                sepsets: Dict[FrozenSet[int], FrozenSet[int]]
                ) -> Tuple[np.ndarray, List[Tuple[int, int]], List[Tuple[int, int, int]]]:
        """Orient unshielded colliders, then apply Meek's rules."""
        p = self.n_vars
        G = adj.astype(np.int8)
        proposals = set()
        ambiguous: List[Tuple[int, int, int]] = []
        for k in range(p):
            neighbours = [int(v) for v in np.flatnonzero(adj[k])]
            for i, j in itertools.combinations(neighbours, 2):
                if adj[i, j]:
                    continue
                verdict = self._is_collider(adj, sepsets, i, k, j)
                if verdict is None:
                    ambiguous.append((i, k, j))
                elif verdict:
                    proposals.add((i, k))
                    proposals.add((j, k))
        # Order-independent conflict handling: an edge proposed in both
        # directions by different colliders stays undirected.
        conflicts = sorted((a, b) for a, b in proposals if a < b and (b, a) in proposals)
        for a, b in proposals:
            if (b, a) not in proposals:
                G[b, a] = 0
        apply_meek_rules(G)
        return G, conflicts, ambiguous

    def learn_structure(self, refresh: bool = False) -> Dict[str, Any]:
        """
        Estimate the graph shared by every target (computed once and cached).

        Returns:
            Dictionary with ``adjacency`` (bool matrix), ``cpdag`` (mark matrix:
            ``cpdag[i, j] == 1 and cpdag[j, i] == 0`` encodes ``i -> j``; both
            marks set encode an undirected edge), ``sepsets`` (separating sets
            recorded by the skeleton search), ``conflicts`` (edges with
            contradictory collider evidence), ``ambiguous_triples`` (unshielded
            triples the collider rule could not classify), and ``n_ci_tests``.
        """
        if self._structure is None or refresh:
            start = self.n_ci_tests
            adj, sepsets = self._learn_skeleton()
            cpdag, conflicts, ambiguous = self._orient(adj, sepsets)
            self._structure = {
                'adjacency': adj,
                'cpdag': cpdag,
                'sepsets': sepsets,
                'conflicts': conflicts,
                'ambiguous_triples': ambiguous,
                'n_ci_tests': self.n_ci_tests - start,
            }
        return self._structure

    # -- blanket queries -----------------------------------------------------------

    def detect_roles(self, target_idx: int) -> Dict[str, List[int]]:
        """
        Report the target's blanket and the role of every member.

        Returns:
            Dictionary of sorted index lists: ``parents`` (``j -> target``),
            ``children`` (``target -> j``), ``undirected`` (adjacent, direction
            not identified), ``spouses`` (non-adjacent co-parents of an
            oriented child), ``neighbors`` and ``blanket``.
        """
        self._check_index(target_idx)
        G = self.learn_structure()['cpdag']
        others = [j for j in range(self.n_vars) if j != target_idx]
        parents = [j for j in others if _directed(G, j, target_idx)]
        children = [j for j in others if _directed(G, target_idx, j)]
        undirected = [j for j in others if _undirected(G, target_idx, j)]
        spouses = sorted({
            s for c in children for s in others
            if s != c and _directed(G, s, c) and not _adjacent(G, s, target_idx)
        })
        neighbors = sorted(parents + children + undirected)
        return {
            'parents': parents,
            'children': children,
            'spouses': spouses,
            'undirected': undirected,
            'neighbors': neighbors,
            'blanket': sorted(set(neighbors) | set(spouses)),
        }

    def detect_blanket(self, target_idx: int) -> Tuple[List[int], List[int], List[int]]:
        """
        Return the oriented ``(parents, children, spouses)`` of a target.

        Neighbours whose direction is not identified from the data are **not**
        in this tuple; use :meth:`detect_roles` or :meth:`classify_nodes`
        (key ``undirected``) for the complete blanket.
        """
        roles = self.detect_roles(target_idx)
        return roles['parents'], roles['children'], roles['spouses']

    def classify_nodes(self, target_idx: int) -> Dict[str, List[int]]:
        """
        Split variables into internal (the target), blanket, and external sets.

        Returns:
            Dictionary with ``internal``, ``blanket``, ``external`` and the role
            lists ``parents``, ``children``, ``spouses``, ``undirected``.
        """
        roles = self.detect_roles(target_idx)
        external = [i for i in range(self.n_vars)
                    if i != target_idx and i not in roles['blanket']]
        return {
            'internal': [target_idx],
            'blanket': roles['blanket'],
            'external': external,
            'parents': roles['parents'],
            'children': roles['children'],
            'spouses': roles['spouses'],
            'undirected': roles['undirected'],
        }

    # -- information measures -----------------------------------------------------

    def compute_mutual_information(self, x_idx: int, y_idx: int) -> float:
        """Gaussian mutual information ``-0.5 * log(1 - r^2)`` in nats.

        The value is exact for jointly Gaussian variables and a lower bound
        on the mutual information of any pair with correlation ``r``.
        """
        self._check_index(x_idx)
        self._check_index(y_idx)
        r = float(self.corr_matrix[x_idx, y_idx]) if x_idx != y_idx else 1.0
        return float(-0.5 * np.log(max(1.0 - r * r, 1e-12)))

    def get_blanket_strength(self, target_idx: int) -> Dict[int, float]:
        """Gaussian mutual information between the target and each blanket member."""
        return {node: self.compute_mutual_information(target_idx, node)
                for node in self.detect_roles(target_idx)['blanket']}

    def get_var_name(self, idx: int) -> str:
        """Name of the variable at ``idx``."""
        return self.var_names[idx]

    def estimate_parent_coefficients(self, target_idx: int,
                                     level: float = 0.95) -> Dict[str, Any]:
        """
        Estimate the target's structural coefficients on its detected parents.

        The coefficients of a linear structural equation are identified once
        the parent set is known. That requires every edge at the target to be
        oriented; if any neighbour is ``undirected``, the result has
        ``identified=False`` and no coefficients (see
        :mod:`framework.estimation`). Coefficients are on the data's original
        scale. Intervals do not account for the data having also been used to
        select the parents.

        Returns:
            Dictionary with ``target``, ``identified``, ``reason``, ``terms``
            (one row per parent: ``variable``, ``lag`` (0), ``name``,
            ``coefficient``, ``std_error``, ``ci_low``, ``ci_high``),
            ``intercept``, ``residual_std``, ``df``, ``n`` and ``level``.
        """
        from .estimation import coefficient_table, ols_with_inference

        roles = self.detect_roles(target_idx)
        result: Dict[str, Any] = {'target': target_idx, 'level': level,
                                  'parents': roles['parents']}
        if roles['undirected']:
            result.update(identified=False, terms=[],
                          reason=("parent set not identified: edges to "
                                  f"{roles['undirected']} have no identified direction"))
            return result
        values = self.data.to_numpy(dtype=float)
        fit = ols_with_inference(values[:, target_idx], values[:, roles['parents']], level)
        result.update(identified=True, reason=None,
                      terms=coefficient_table(fit, roles['parents'], self.var_names),
                      intercept=fit['intercept'], residual_std=fit['residual_std'],
                      df=fit['df'], n=fit['n'])
        return result


# ---------------------------------------------------------------------------
# Dynamic detector
# ---------------------------------------------------------------------------

class DynamicMarkovBlanket(MarkovBlanket):
    """
    Detect contemporaneous and lagged Markov-blanket structure in time-indexed data.

    The contemporaneous (``current``) blanket is the static blanket of the
    pooled rows. For each lag ``k`` in ``1..lag`` the detector reports:

    * ``parents``: variables ``j`` with ``j_{t-k} -> target_t``;
    * ``children``: variables ``i != target`` with ``target_{t-k} -> i_t``;
    * ``spouses``: variables ``j != target`` with ``j_{t-k} -> i_t`` for some
      lag-``k`` child ``i``;
    * ``undirected``: always empty (lagged edges are oriented by time).

    Args:
        data: Observations. Rows that share a time value form one time slice.
        time_column: Column holding the time stamp. Without one, every row is
            its own successive time point.
        lag: Number of previous time slices to stack (``>= 0``).
        alpha: Significance level for each test.
        max_cond_size: See :class:`MarkovBlanket`.
        collider_rule: See :class:`MarkovBlanket`.
        lag_conditioning: ``'past'`` (default) conditions each lagged test on
            all other lagged columns; ``'pairwise'`` uses unconditioned tests.
    """

    def __init__(self, data: DataLike,
                 time_column: Optional[Union[str, int]] = None,
                 lag: int = 1, alpha: float = 0.05,
                 max_cond_size: Optional[int] = None,
                 lag_conditioning: str = 'past',
                 collider_rule: str = 'maxp'):
        if int(lag) != lag or lag < 0:
            raise ValueError("lag must be a non-negative integer")
        if lag_conditioning not in ('past', 'pairwise'):
            raise ValueError("lag_conditioning must be 'past' or 'pairwise'")
        self.lag = int(lag)
        self.time_column = time_column
        self.lag_conditioning = lag_conditioning

        if time_column is not None:
            if isinstance(data, pd.DataFrame):
                if isinstance(time_column, str):
                    self.time_values = data[time_column].to_numpy()
                    data_no_time = data.drop(columns=[time_column])
                else:
                    self.time_values = data.iloc[:, time_column].to_numpy()
                    data_no_time = data.drop(data.columns[time_column], axis=1)
            elif isinstance(data, torch.Tensor):
                if not isinstance(time_column, int):
                    raise ValueError("For tensor data, time_column must be an integer index")
                self.time_values = data[:, time_column].detach().cpu().numpy()
                data_no_time = torch.cat([data[:, :time_column], data[:, time_column + 1:]], dim=1)
            else:
                raise TypeError("time_column requires a DataFrame or tensor input")
        else:
            self.time_values = np.arange(len(data))
            data_no_time = data

        super().__init__(data_no_time, alpha=alpha, max_cond_size=max_cond_size,
                         collider_rule=collider_rule)
        self._warned_fallback = False
        self._create_lagged_representation()

    def _create_lagged_representation(self) -> None:
        """Stack each time slice with its ``lag`` predecessors.

        Rows within a slice are paired with rows of earlier slices by their
        order, so every slice must contain the same number of rows.

        Raises:
            ValueError: If there are no more time points than ``lag`` or the
                slices differ in size.
        """
        unique_times = np.sort(np.unique(self.time_values))
        n_times = len(unique_times)
        if n_times <= self.lag:
            raise ValueError(
                f"need more than lag={self.lag} distinct time points; got {n_times}")
        values = self.data.to_numpy(dtype=float)
        slices = [values[self.time_values == t] for t in unique_times]
        sizes = sorted({len(s) for s in slices})
        if len(sizes) != 1:
            raise ValueError(
                f"every time point must contain the same number of rows; got sizes {sizes}")

        lagged = np.vstack([
            np.hstack([slices[t_idx - k] for k in range(self.lag + 1)])
            for t_idx in range(self.lag, n_times)
        ])
        columns = []
        for k in range(self.lag + 1):
            prefix = f"lag_{k}_" if k > 0 else ""
            columns.extend(f"{prefix}{name}" for name in self.var_names)
        self.lagged_data = pd.DataFrame(lagged, columns=columns)
        self.lagged_corr_matrix = safe_correlation_matrix(lagged)
        # Independence tests over the stacked columns (contributed in #3).
        # Column k * n_vars + i holds variable i at lag k (k = 0 is current).
        self._lagged_detector = MarkovBlanket(self.lagged_data, alpha=self.alpha,
                                              max_cond_size=0)

    def _lag_column(self, var_idx: int, k: int) -> int:
        return k * self.n_vars + var_idx

    def _lagged_dependent(self, current_var: int, lagged_col: int) -> bool:
        """Whether ``current_var`` at time t depends on stacked column ``lagged_col``."""
        cond: List[int] = []
        if self.lag_conditioning == 'past':
            past = range(self.n_vars, self.n_vars * (self.lag + 1))
            cond = [c for c in past if c != lagged_col]
            if len(self.lagged_data) - len(cond) - 3 < 1:
                if not self._warned_fallback:
                    warnings.warn(
                        "too few lagged rows to condition on the full past "
                        f"({len(self.lagged_data)} rows, {len(cond)} conditioning "
                        "columns); falling back to pairwise lagged tests",
                        RuntimeWarning, stacklevel=3)
                    self._warned_fallback = True
                cond = []
        _, independent = self._lagged_detector._conditional_independence_test(
            current_var, lagged_col, cond)
        return not independent

    def _lag_roles(self, target_idx: int, k: int) -> Dict[str, List[int]]:
        n = self.n_vars
        parents = [j for j in range(n)
                   if self._lagged_dependent(target_idx, self._lag_column(j, k))]
        children = [i for i in range(n) if i != target_idx
                    and self._lagged_dependent(i, self._lag_column(target_idx, k))]
        spouses = sorted({
            j for child in children for j in range(n) if j != target_idx
            and self._lagged_dependent(child, self._lag_column(j, k))
        })
        return {'parents': parents, 'children': children,
                'spouses': spouses, 'undirected': []}

    def detect_dynamic_blanket(self, target_idx: int,
                               current_only: bool = False) -> Dict[str, Dict[str, Any]]:
        """
        Detect contemporaneous and lagged blanket components of a target.

        Args:
            target_idx: Index of the target variable (time column excluded).
            current_only: If True, skip the lagged tests (lag entries are empty).

        Returns:
            ``{'dynamic_components': ..., 'dynamic_classifications': ...}``,
            each keyed by ``'current'`` and ``'lag_1'`` ... ``'lag_<lag>'``.
        """
        roles = self.detect_roles(target_idx)
        components: Dict[str, Dict[str, List[int]]] = {
            'current': {key: roles[key] for key in ROLE_KEYS},
        }
        for k in range(1, max(1, self.lag) + 1):
            if current_only or self.lag <= 0:
                components[f'lag_{k}'] = {key: [] for key in ROLE_KEYS}
            else:
                components[f'lag_{k}'] = self._lag_roles(target_idx, k)
        return {
            'dynamic_components': components,
            'dynamic_classifications': self._create_dynamic_classifications(target_idx, components),
        }

    def _create_dynamic_classifications(self, target_idx: int,
                                        dynamic_blanket: Dict[str, Dict[str, List[int]]]
                                        ) -> Dict[str, Dict[str, List[int]]]:
        """Internal / blanket / external split for each time key.

        A node's own lag (a self-parent) remains in the reported ``parents``
        so lag-coefficient estimation can use it, but the target is never a
        member of its own blanket: the split is pairwise disjoint and complete.
        """
        classifications = {}
        for key, comps in dynamic_blanket.items():
            members = sorted(set().union(*(comps.get(role, []) for role in ROLE_KEYS))
                             - {target_idx})
            classifications[key] = {
                'internal': [target_idx],
                'blanket': members,
                'external': [i for i in range(self.n_vars)
                             if i != target_idx and i not in members],
            }
        return classifications

    def classify_dynamic_nodes(self, target_idx: int) -> Dict[str, Dict[str, List[int]]]:
        """Internal / blanket / external split for each time key."""
        return self.detect_dynamic_blanket(target_idx)['dynamic_classifications']

    def estimate_lag_coefficients(self, target_idx: int, terms: str = 'detected',
                                  level: float = 0.95) -> Dict[str, Any]:
        """
        Estimate autoregressive coefficients of ``target_t`` on lagged variables.

        Args:
            target_idx: Index of the target variable.
            terms: ``'detected'`` regresses on the lag parents found at every
                lag ``1..lag``; ``'all'`` regresses on the whole stacked past
                (the unrestricted VAR row, which needs no selection).
            level: Confidence level of the intervals.

        Lagged edges are oriented by time, so the parent set is always
        identified here, assuming no contemporaneous effects and no hidden
        drivers. With ``terms='detected'`` the intervals ignore selection
        uncertainty.

        Returns:
            Dictionary with ``target``, ``terms`` (rows with ``variable``,
            ``lag``, ``name``, ``coefficient``, ``std_error``, ``ci_low``,
            ``ci_high``), ``intercept``, ``residual_std``, ``df``, ``n`` and
            ``level``.
        """
        from .estimation import coefficient_table, ols_with_inference

        if terms not in ('detected', 'all'):
            raise ValueError("terms must be 'detected' or 'all'")
        self._check_index(target_idx)
        if self.lag <= 0:
            raise ValueError("lag coefficients need lag >= 1")
        selected = []
        for k in range(1, self.lag + 1):
            parents = (self._lag_roles(target_idx, k)['parents'] if terms == 'detected'
                       else list(range(self.n_vars)))
            selected.extend((k, j) for j in parents)
        values = self.lagged_data.to_numpy(dtype=float)
        columns = [self._lag_column(j, k) for k, j in selected]
        fit = ols_with_inference(values[:, target_idx], values[:, columns], level)
        return {
            'target': target_idx,
            'level': level,
            'terms': coefficient_table(fit, [j for _, j in selected], self.var_names,
                                       lags=[k for k, _ in selected]),
            'intercept': fit['intercept'],
            'residual_std': fit['residual_std'],
            'df': fit['df'],
            'n': fit['n'],
        }
