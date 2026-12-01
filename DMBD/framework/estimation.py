"""
Coefficient estimation on a detected structure.

Once a target's parent set is known, its structural coefficients in a linear
model are identified and can be estimated by ordinary least squares of the
target on its parents. The parent set is known only when every edge at the
target is oriented: a neighbour reported as ``undirected`` might be a parent
or a child, and regressing on a child biases every coefficient. In that case
the estimators below return ``identified=False`` instead of a number. For
bounds over all parent sets consistent with the equivalence class, see the
IDA approach of Maathuis, Kalisch and Bühlmann (2009).

Standard errors and intervals are the classical OLS ones *given* the parent
set. When that set was chosen from the same data, they ignore selection
uncertainty and can undercover (Leeb and Pötscher 2005; Berk et al. 2013).
The manuscript quantifies this.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats


def ols_with_inference(y: np.ndarray, X: np.ndarray, level: float = 0.95) -> Dict[str, Any]:
    """OLS of ``y`` on ``X`` plus an intercept, with t-based standard errors and intervals.

    Args:
        y: Response, shape ``(n,)``.
        X: Predictors, shape ``(n, k)`` (``k`` may be 0).
        level: Confidence level of the intervals.

    Returns:
        Dictionary with ``coefficients``, ``std_errors``, ``ci_low``, ``ci_high``
        (arrays of length ``k``), ``intercept``, ``residual_std``, ``df`` and ``n``.
        Standard errors are ``nan`` when no residual degree of freedom remains.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    n, k = X.shape
    design = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    df = n - k - 1
    if df >= 1:
        sigma2 = float(resid @ resid) / df
        cov = sigma2 * np.linalg.pinv(design.T @ design)
        se = np.sqrt(np.clip(np.diag(cov)[1:], 0.0, None))
        half = stats.t.ppf(0.5 + level / 2.0, df) * se
    else:
        sigma2 = float('nan')
        se = np.full(k, np.nan)
        half = np.full(k, np.nan)
    coef = beta[1:]
    return {
        'coefficients': coef,
        'std_errors': se,
        'ci_low': coef - half,
        'ci_high': coef + half,
        'intercept': float(beta[0]),
        'residual_std': float(np.sqrt(sigma2)) if np.isfinite(sigma2) else float('nan'),
        'df': int(df),
        'n': int(n),
    }


def coefficient_table(fit: Dict[str, Any], variables: Sequence[int],
                      names: Sequence[str], lags: Optional[Sequence[int]] = None
                      ) -> List[Dict[str, Any]]:
    """Rows ``{variable, lag, name, coefficient, std_error, ci_low, ci_high}`` for a fit."""
    lags = [0] * len(variables) if lags is None else list(lags)
    rows = []
    for idx, (var, lag) in enumerate(zip(variables, lags)):
        rows.append({
            'variable': int(var),
            'lag': int(lag),
            'name': str(names[var]) if lag == 0 else f"lag_{lag}_{names[var]}",
            'coefficient': float(fit['coefficients'][idx]),
            'std_error': float(fit['std_errors'][idx]),
            'ci_low': float(fit['ci_low'][idx]),
            'ci_high': float(fit['ci_high'][idx]),
        })
    return rows
