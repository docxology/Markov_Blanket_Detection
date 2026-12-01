# Worked examples

Each example has a known answer. Each is implemented as a deterministic
function in
[`DMBD/benchmarks/worked_examples.py`](../DMBD/benchmarks/worked_examples.py),
and its result is asserted by the manuscript analysis. The outputs below come
from those functions. Reproduce them all from `DMBD/` with:

```bash
PYTHONPATH=. python -m benchmarks.worked_examples
```

## 1. What is identifiable: chain, fork, collider

Three variables, weights 0.8, *n* = 1000. We ask about the middle variable B.

| Generating graph | Roles of B | Blanket of A | B's parent coefficients |
| --- | --- | --- | --- |
| chain A → B → C | undirected: A, C | {B} | not identified |
| fork A ← B → C | undirected: A, C | {B} | not identified |
| collider A → B ← C | parents: A, C | {B, C} | A: 0.859, C: 0.825 (true 0.8) |

The chain and the fork imply the same independencies (A ⫫ C | B), so no
observational method can tell them apart. DMBD reports their edges as
`undirected` and declines to estimate B's coefficients, since it does not
know which neighbours are parents. In the collider, A and C are marginally
independent but dependent given B. That is enough to orient both edges, to
place C in A's blanket as a spouse, and to identify B's structural equation.

```python
import numpy as np
import pandas as pd
from benchmarks.synthetic import sample_sem
from framework.markov_blanket import MarkovBlanket

B = np.zeros((3, 3))
B[1, 0] = B[1, 2] = 0.8                       # A -> B <- C
data = pd.DataFrame(sample_sem(B, 1000, np.random.default_rng([0, 2])), columns=list("ABC"))
mb = MarkovBlanket(data)
mb.detect_roles(1)                 # {'parents': [0, 2], 'children': [], ...}
mb.estimate_parent_coefficients(1)["terms"]
# [{'name': 'A', 'coefficient': 0.859, 'ci_low': ..., 'ci_high': ...}, {'name': 'C', ...}]
```

## 2. An action–perception loop

`sensorimotor_var()` builds a four-variable VAR(1) ring,
external → sensory → internal → active → external. Every coupling is 0.5 and
every self-loop is 0.4. We simulate *T* = 2000 steps.

| Variable | lag-1 parents | lag-1 children | lag-1 spouses |
| --- | --- | --- | --- |
| external | external, active | sensory | sensory |
| sensory | external, sensory | internal | internal |
| internal | sensory, internal | active | active |
| active | internal, active | external | external |

The lagged blanket of the internal state is {sensory, active}. External
states are outside it: internal and external states interact only through
the blanket. This is the sparse-coupling picture of a Markov blanket from the
free-energy literature, recovered here from data. Regressing each variable on
its detected lag parents recovers every coefficient to within 0.025 (true
0.4 and 0.5; Figure 7 of the manuscript).

```python
from benchmarks.synthetic import sample_var1, sensorimotor_var
from framework.markov_blanket import DynamicMarkovBlanket

A, roles = sensorimotor_var()
names = ["external", "sensory", "internal", "active"]
X = pd.DataFrame(sample_var1(A, 2000, np.random.default_rng(1)), columns=names)
dmb = DynamicMarkovBlanket(X, lag=1)
dmb.detect_dynamic_blanket(2)["dynamic_components"]["lag_1"]
# {'parents': [1, 2], 'children': [3], 'spouses': [3], 'undirected': []}
dmb.estimate_lag_coefficients(2)["terms"]      # lag_1_sensory ~0.51, lag_1_internal ~0.42
```

Two caveats. First, this is a linear Gaussian system with lag-1 coupling
only; it illustrates the definition and is not evidence that real systems
have such blankets. Second, the contemporaneous ("current") blanket of the
internal state, computed by pooling rows as if they were independent, also
comes out as {sensory, active} here. That happens only because every
same-time association is inherited from the shared past. For time series,
read the lagged roles.

## 3. An autocorrelated driver (pull request 3)

`y_t = 0.9 x_{t-1} + noise`, where `x` is AR(1) with coefficient 0.8.

| Lagged test | lag-1 parents of y |
| --- | --- |
| before pull request 3 | none (lagged indices were treated as out of range) |
| `lag_conditioning='pairwise'` | x, y |
| `lag_conditioning='past'` (default) | x |

`y_{t-1}` predicts `y_t` only because both depend on the autocorrelated `x`.
Conditioning on the rest of the past removes that association. The
manuscript's calibration study generalises the point: for independent AR(1)
series with coefficient 0.9 and *T* = 500, pairwise tests report a false lag
about 60% of the time, whereas past-conditioned tests stay near the nominal
5%.

## 4. When the order of columns mattered

In the static test fixture, X1 → X3 ← X2 is a collider, and X1 and X2 share
the parent X0. Conditioning on the collider X3 induces a negative
association that nearly cancels the positive one inherited from X0
(population partial correlation 0.080). The test of X1 ⫫ X2 | X3 therefore
passes at *n* = 100 (*p* = 0.076). If the search happens to find {X3} before
{X0} as the separating set, the collider is missed. The classic rule gives
two different graphs across the 120 column orders. The default max-p rule
consults the separating set with the largest *p*-value, {X0} (*p* = 0.744),
and gives the same graph for every order.

```python
MarkovBlanket(data, collider_rule="sepset")   # classic PC: order-dependent
MarkovBlanket(data)                           # max-p (default): order-independent
```

## 5. Where the linear test fails

`nonlinear_confounding()` draws `X = Z**2 + e` and `Y = Z**2 + e'` with
symmetric `Z`. X and Y are independent given Z. But `Z**2` is uncorrelated
with `Z`, so partial correlation cannot remove it, and the test of
X ⫫ Y | Z rejects with *p* ≈ 0. The detector reports a spurious X–Y edge, and
the rejection rate stays at 100% at every sample size tested
(manuscript, calibration section). Non-Gaussian noise with linear links is
harmless to the test's size. Nonlinear dependence through a confounder is
not. Use a nonparametric conditional-independence test for such data; none
is built in yet (see `TODO.md`).

## 6. Estimating effects after detection

| Method | When it returns numbers | Intervals |
| --- | --- | --- |
| `MarkovBlanket.estimate_parent_coefficients(t)` | only when every edge at `t` is oriented (`identified=True`) | OLS *t*-intervals given the detected parents |
| `DynamicMarkovBlanket.estimate_lag_coefficients(t, terms='detected')` | always (lagged edges are oriented by time) | same, given the detected lag parents |
| `DynamicMarkovBlanket.estimate_lag_coefficients(t, terms='all')` | always | the unrestricted VAR row; no selection involved |

On the benchmark graphs:

- **Identified and correct.** When the detected parent set is identified and
  correct, coefficient errors match those of an oracle that knows the true
  parents, and 95% intervals cover at about the nominal rate.
- **Selection costs coverage.** Intervals for lag terms selected from the
  same data undercover, because a falsely selected zero coefficient was
  selected precisely for looking non-zero. The unrestricted regression keeps
  nominal coverage.

The manuscript's parameter-recovery section gives the numbers.
