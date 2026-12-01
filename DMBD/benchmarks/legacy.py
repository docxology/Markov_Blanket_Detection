"""
Frozen copy of the pre-0.2.0 static detector, kept only as a benchmark baseline.

The logic below reproduces ``MarkovBlanket.detect_blanket`` from commit
``688837a`` (``DMBD/framework/markov_blanket.py`` after #3), trimmed to the
static path:

* marginal Fisher-z screen on the correlation matrix;
* pruning of a neighbour that becomes independent of the target given any
  single other variable, or given all remaining variables, using a residual
  Pearson test;
* a neighbour is called a *parent* when some other neighbour separates it from
  the target, otherwise a *child*;
* a *spouse* is a non-neighbour dependent on a child and still dependent on
  the target given that child plus the other neighbours.

Do not use this class for analysis; see :class:`framework.markov_blanket.MarkovBlanket`.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


class LegacyMarkovBlanket:
    """Pre-0.2.0 heuristic detector (static path only)."""

    def __init__(self, data: pd.DataFrame, alpha: float = 0.05):
        self.alpha = alpha
        self.data = pd.DataFrame(data)
        self.corr_matrix = np.corrcoef(self.data.values, rowvar=False)
        self.n_vars = self.data.shape[1]

    def _conditional_independence_test(self, x_idx: int, y_idx: int,
                                       z_indices: Optional[List[int]] = None
                                       ) -> Tuple[float, bool]:
        if x_idx >= self.n_vars or y_idx >= self.n_vars:
            return 1.0, True
        if z_indices is None or len(z_indices) == 0:
            corr_val = self.corr_matrix[x_idx, y_idx]
            z_val = 0.5 * np.log((1 + corr_val) / (1 - corr_val + 1e-10))
            std_err = 1 / np.sqrt(self.data.shape[0] - 3)
            p_val = 2 * (1 - stats.norm.cdf(abs(z_val) / std_err))
            return p_val, p_val > self.alpha
        x_data = self.data.iloc[:, x_idx].values
        y_data = self.data.iloc[:, y_idx].values
        z_data = self.data.iloc[:, z_indices].values
        x_resid = self._residualize(x_data, z_data)
        y_resid = self._residualize(y_data, z_data)
        _, p_val = stats.pearsonr(x_resid, y_resid)
        return p_val, p_val > self.alpha

    @staticmethod
    def _residualize(target: np.ndarray, predictors: np.ndarray) -> np.ndarray:
        if len(predictors.shape) == 1:
            predictors = predictors.reshape(-1, 1)
        design = np.column_stack([np.ones(predictors.shape[0]), predictors])
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        return target - design @ beta

    def detect_blanket(self, target_idx: int) -> Tuple[List[int], List[int], List[int]]:
        """Return ``(parents, children, spouses)`` as the legacy heuristic did."""
        parents: List[int] = []
        children: List[int] = []
        spouses: List[int] = []

        neighbors = []
        for i in range(self.n_vars):
            if i == target_idx:
                continue
            _, is_independent = self._conditional_independence_test(target_idx, i)
            if is_independent:
                continue
            mediated = False
            for k in range(self.n_vars):
                if k in (target_idx, i):
                    continue
                _, indep_given_k = self._conditional_independence_test(target_idx, i, [k])
                if indep_given_k:
                    mediated = True
                    break
            if not mediated:
                others = [j for j in range(self.n_vars) if j not in (target_idx, i)]
                if others:
                    _, mediated = self._conditional_independence_test(target_idx, i, others)
            if not mediated:
                neighbors.append(i)

        for i in neighbors:
            is_child = True
            for j in neighbors:
                if i == j:
                    continue
                _, is_independent = self._conditional_independence_test(target_idx, i, [j])
                if is_independent:
                    is_child = False
                    break
            (children if is_child else parents).append(i)

        for child in children:
            cond_base = [j for j in neighbors if j != child]
            for i in range(self.n_vars):
                if i == target_idx or i in neighbors or i in spouses:
                    continue
                _, is_independent = self._conditional_independence_test(child, i)
                if not is_independent:
                    _, spouse_indep = self._conditional_independence_test(
                        target_idx, i, [child] + cond_base)
                    if not spouse_indep:
                        spouses.append(i)
        return parents, children, spouses
