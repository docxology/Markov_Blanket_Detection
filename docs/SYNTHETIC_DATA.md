# Synthetic data

Every claim about DMBD's accuracy rests on synthetic data with a known
answer. This guide lists the generators, their conventions and parameters,
and how to reproduce any dataset from its seed. The canonical generators are
in [`DMBD/benchmarks/synthetic.py`](../DMBD/benchmarks/synthetic.py), which is
installed with the package as `benchmarks.synthetic`.

## Conventions

- **Weight matrix `B`** (static models): `B[child, parent] != 0` for every
  edge `parent -> child`. Rows are structural equations:
  `X_i = sum_j B[i, j] f(X_j) + s_i E_i`.
- **Lag matrix `A`** (time series): `A[i, j] != 0` when `j_{t-1}` drives
  `i_t`. Rows are VAR(1) equations: `x_t = A x_{t-1} + e_t`.
- **Seeds.** Every function takes an explicit `numpy.random.Generator`. The
  benchmarks seed by condition, for example `np.random.default_rng([n, r])`
  for replicate `r` at sample size `n`, so any single dataset can be
  regenerated on its own.
- **Noise scale.** Noise has unit variance in every family. A weight
  therefore means the same thing whatever the noise.

## Static structural models

| Function | Produces |
| --- | --- |
| `random_dag(n_vars, expected_degree, rng, weight_range=(0.5, 1.0))` | Erdős–Rényi DAG in a random causal order; weights uniform on `±weight_range` |
| `sample_sem(B, n, rng, noise_std=None, noise='gaussian', link='linear')` | `n` rows from the structural equations, in topological order |
| `sample_linear_gaussian(B, n, rng, noise_std=None)` | shorthand for Gaussian noise with a linear link |
| `nonlinear_confounding(n, rng, noise_scale=0.5)` | columns `(X, Y, Z)` with `X <- Z -> Y` through `Z**2` |

### Noise families

| `noise=` | Distribution | Variance | Excess kurtosis |
| --- | --- | --- | --- |
| `'gaussian'` | standard normal | 1 | 0 |
| `'t3'` | Student *t*(3) / √3 | 1 | infinite in theory; heavy tails |
| `'uniform'` | uniform on ±√3 | 1 | −1.2 |
| `'laplace'` | Laplace, scale 1/√2 | 1 | 3 |

### Links

| `link=` | `f(x)` | What it tests |
| --- | --- | --- |
| `'linear'` | `x` | the detector's assumed model |
| `'tanh'` | `tanh(x)` | monotone, saturating nonlinearity; correlation still sees it |
| `'quadratic'` | `x**2` | non-monotone; invisible to correlation when `x` is symmetric |

### Ground truth helpers

- `true_cpdag(B)`: the equivalence class that observational data can
  identify, in the mark-matrix encoding used by the detector.
- `dag_roles(B, t)`: the generating graph's parents, children, spouses and
  blanket for target `t`.
- `population_correlation(B, noise_std)`: the implied correlation matrix.
  Combine it with `framework.markov_blanket.partial_correlation` to check
  faithfulness margins before trusting a design. The manuscript uses this
  to show that a former test fixture had an edge with a minimum partial
  correlation of 0.014.
- `topological_order(B)`: a causal order (raises `ValueError` on a cycle).

```python
import numpy as np
from benchmarks.synthetic import random_dag, sample_sem, true_cpdag, dag_roles
from framework.markov_blanket import MarkovBlanket

rng = np.random.default_rng([500, 0])        # n = 500, replicate 0
B = random_dag(10, expected_degree=2.0, rng=rng)
X = sample_sem(B, 500, rng, noise='laplace')
detector = MarkovBlanket(X)
for t in range(10):
    print(t, dag_roles(B, t)['blanket'], detector.detect_roles(t)['blanket'])
```

## Time-series models

| Function | Produces |
| --- | --- |
| `random_var1(n_vars, rng, cross_prob=0.25, self_range=(0.2, 0.5), cross_range=(0.3, 0.6), max_radius=0.9)` | sparse stable lag matrix with self-loops; rescaled so its spectral radius stays below `max_radius` |
| `sample_var1(A, n_steps, rng, burn_in=200)` | `n_steps` rows of `x_t = A x_{t-1} + e_t` (unit Gaussian noise) after discarding `burn_in` steps |
| `sensorimotor_var(n_vars_per_role=1, self_weight=0.4, coupling=0.5)` | the lag matrix of an action–perception loop, plus the indices of each role |

`sensorimotor_var` couples four groups in a ring:
external → sensory → internal → active → external. Each variable also
depends on its own past. Internal states can reach external states only
through sensory and active states. This is the sparse-coupling picture of a
Markov blanket, so the detector's lagged blanket of the internal state
should be exactly {sensory, active}, and it is (see [examples](EXAMPLES.md)).
The ring's spectral radius is `self_weight + coupling`, which must stay
below 1.

## Other synthetic sources in the repository

- **Test fixtures** in [`DMBD/tests/`](../DMBD/tests/):
  - the static fixture: X0 → X1, X0 → X2, X1 → X3 ← X2, X4 isolated;
    n = 100, seed 42;
  - the cognitive fixture: X0 → X2 ← X1, X2 → X4, X2 → X5 ← X3; n = 200;
  - the dynamic fixture: five slices of 20 rows with no temporal dependence.
  The [manuscript](manuscript/04_results.md) analyses all three.
- **Example data:** `src/examples.generate_synthetic_data(...)` makes random
  upper-triangular graphs for the tutorial examples. With `temporal=True`
  it adds an autoregressive term of weight `temporal_strength`. It reseeds
  NumPy's global state (seed 42), so prefer `benchmarks.synthetic` for
  experiments.
- **Gridworld:** [`src/gridworld_simulation.py`](../DMBD/src/gridworld_simulation.py)
  renders a Gaussian profile moving on a circle (see [GRIDWORLD.md](GRIDWORLD.md)).
  It is deterministic, and each cell is a smooth function of one latent
  angle, so it is not a good test of conditional-independence methods.

## Studies built on these generators

[`DMBD/benchmarks/run_manuscript_analysis.py`](../DMBD/benchmarks/run_manuscript_analysis.py)
runs every study and writes one CSV per table to `output/data/`:

| Table | Question | Module |
| --- | --- | --- |
| `static_benchmark` | Blanket and orientation accuracy against *n*, per collider rule and the legacy heuristic | `run_manuscript_analysis` |
| `lag_benchmark` | Lag-parent precision and recall, pairwise against past-conditioned | `run_manuscript_analysis` |
| `ci_size`, `ci_robustness`, `ci_power` | Type I error and power of the CI test | `calibration` |
| `lag_calibration` | False lags for independent autocorrelated series | `calibration` |
| `structural_null`, `alpha_sweep` | False edges on an empty graph; accuracy against `alpha` | `calibration` |
| `noise_robustness` | Accuracy under non-Gaussian noise and a `tanh` link | `calibration` |
| `static_recovery`, `lag_recovery` | Coefficient error and interval coverage | `recovery` |
