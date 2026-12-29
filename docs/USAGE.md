# Setup and input data

## Install

From the repository root, create an isolated Python 3.9+ environment. The
commands below use Python 3.12 and prefer the official CPU-only PyTorch
index. Package dependencies are declared in
[DMBD/pyproject.toml](../DMBD/pyproject.toml).

```bash
uv venv --python 3.12 DMBD/.venv
uv pip install --python DMBD/.venv/bin/python \
  --index https://download.pytorch.org/whl/cpu \
  --index https://pypi.org/simple -e "./DMBD[test]"
source DMBD/.venv/bin/activate
```

If `download.pytorch.org` is unreachable, drop that `--index` line. PyPI's
default `torch` wheel works, though it is larger. Install ffmpeg to render
the gridworld MP4 animations.

For runnable examples with known answers, see [EXAMPLES.md](EXAMPLES.md). For
the generators behind the benchmarks, see [SYNTHETIC_DATA.md](SYNTHETIC_DATA.md).

## Inspect a static blanket

Pass a DataFrame (or a NumPy array, or a CPU tensor) with one numeric
variable per column and one observation per row. Values must be finite.
Target indices are zero-based column positions.

```python
import numpy as np
import pandas as pd
from framework.markov_blanket import MarkovBlanket

rng = np.random.default_rng(7)
a = rng.normal(size=500)
b = rng.normal(size=500)
c = 0.8 * a + 0.8 * b + 0.6 * rng.normal(size=500)  # a -> c <- b
d = 0.8 * c + 0.6 * rng.normal(size=500)            # c -> d
data = pd.DataFrame({"a": a, "b": b, "c": c, "d": d})

detector = MarkovBlanket(data, alpha=0.05)
print(detector.detect_roles(2))
# {'parents': [0, 1], 'children': [3], 'spouses': [], 'undirected': [],
#  'neighbors': [0, 1, 3], 'blanket': [0, 1, 3]}
```

`detect_roles` and `classify_nodes` return these keys:

| Key | Meaning |
| --- | --- |
| `parents` | oriented edges into the target (`j -> target`) |
| `children` | oriented edges out of the target (`target -> j`) |
| `undirected` | adjacent variables whose direction the data do not identify |
| `spouses` | non-adjacent co-parents of an oriented child |
| `neighbors` | parents, children and undirected neighbors (`detect_roles` only) |
| `blanket` | neighbors and spouses |
| `internal` / `external` | the target itself; everything outside the blanket (`classify_nodes` only) |

**Read `blanket` first.** Under faithfulness, blanket membership is
identifiable from observational data. Edge directions are identifiable only
up to Markov equivalence. For example, in a chain `a -> b -> c` every edge
stays `undirected`, because `a <- b <- c` implies the same independencies. Only
unshielded colliders and the edges that Meek's rules derive from them are
oriented. `detect_blanket(target)` returns just the oriented
`(parents, children, spouses)`, kept for backwards compatibility. Use
`detect_roles` when you need the whole blanket. See the [Python API](api/README.md) for the result schemas.

### Options

| Argument | Default | Effect |
| --- | --- | --- |
| `alpha` | `0.05` | Level of each partial-correlation test. Lower it for large samples, because errors at a fixed level do not vanish as *n* grows. |
| `max_cond_size` | `None` | Caps the conditioning-set size in the skeleton search, which bounds run time on dense graphs. It is always capped at `n - 4`. |
| `collider_rule` | `'maxp'` | Selects how unshielded triples are oriented: `'maxp'` (largest *p*-value separating set), `'majority'`, `'conservative'`, or `'sepset'` (classic PC, which depends on column order). |

`learn_structure()` returns the estimated CPDAG, the separating sets, any
orientation conflicts, ambiguous triples, and the number of tests. The graph
is learned once per detector and shared by all targets.

### Assumptions

The tests assume approximately linear-Gaussian dependence, exchangeable rows,
no unmeasured common causes, and faithfulness. Near-cancelling paths make
true edges look absent. Each test runs at level `alpha` with no multiplicity
correction, so treat role lists as screening output. See the
[manuscript](manuscript/README.md) for the evidence and its limits.

## Inspect time-indexed inputs

Pass `time_column` and `lag` to
[`DynamicMarkovBlanket`](../DMBD/framework/markov_blanket.py).

- **Time slices.** Rows that share a time stamp form a slice. Every slice
  must have the same number of rows, and rows are paired across slices by
  their order within the slice (records are not joined by identity).
- **No time column.** Without one, each row is its own successive time
  point.
- **Stacking.** Each slice is stacked with its `lag` predecessors in
  `lagged_data`. Column `k * n_vars + i` holds variable `i` at lag `k`.

```python
from framework.markov_blanket import DynamicMarkovBlanket

dmb = DynamicMarkovBlanket(frame, time_column="time", lag=1)
result = dmb.detect_dynamic_blanket(target_idx=0)
result["dynamic_components"]["current"]  # parents, children, spouses and undirected
result["dynamic_components"]["lag_1"]    # lagged roles; never 'undirected'
```

For each lag `k`, the lag-`k` roles are:

- **parents**: `j` with `j_{t-k} -> target_t`;
- **children**: `i` with `target_{t-k} -> i_t`;
- **spouses**: other drivers `j_{t-k}` of those children.

By default (`lag_conditioning='past'`), each lagged test conditions on every
other stacked past column. This Granger-style test can reduce spurious lags
from autocorrelation, as shown in the [worked example](EXAMPLES.md#3-an-autocorrelated-driver-pull-request-3).
`lag_conditioning='pairwise'` keeps the
unconditioned tests contributed in pull request 3. With too few rows to
condition on the whole past, the detector warns and falls back to pairwise
tests. Contemporaneous variables are not conditioned on, so a lagged child
can reflect an effect transmitted through a same-time link.

## Estimate effects after detection

```python
detector.estimate_parent_coefficients(2)
# {'identified': True, 'parents': [0, 1],
#  'terms': [{'name': 'a', 'coefficient': ..., 'std_error': ..., 'ci_low': ..., 'ci_high': ...}, ...],
#  'intercept': ..., 'residual_std': ..., 'df': ..., 'n': ...}
dmb.estimate_lag_coefficients(0)               # regress on detected lag parents
dmb.estimate_lag_coefficients(0, terms="all")  # unrestricted VAR row
```

- **Static coefficients.** These are OLS estimates on the data's original
  scale. They are returned only when every edge at the target is oriented.
  With an `undirected` neighbour the parent set is unknown, and the result
  is `identified=False` with a `reason`.
- **Interval coverage.** Intervals condition on the selected regressors. For
  lag terms selected from the same data they undercover; use `terms="all"`
  when you need nominal coverage. The
  [manuscript](manuscript/README.md) quantifies both cases.

## Analyzer and descriptive labels

[`DMBDAnalyzer`](../DMBD/src/dmbd_analyzer.py) wraps the detectors. When
given a `time_column`, it drops that column from every static analysis,
so target indices always refer to the non-time columns.
`CognitiveIdentification` relabels a blanket descriptively:

| Label | Blanket role |
| --- | --- |
| `sensory` | oriented parents |
| `action` | oriented children |
| `internal_state` | spouses and two-way lagged couplings |
| `unresolved` | undirected neighbours |
| `below_threshold` | oriented neighbours whose Gaussian mutual information with the target falls below `threshold` |

These labels are a convention for graphical roles. They are not estimates of
the free-energy principle's sensory, active, and internal partition.

## Verify locally

```bash
python DMBD/run_tests.py
```

`DMBD/run_tests.py` discovers every module under `DMBD/tests/`,
works from any directory, and writes `test_results.txt`, `dmbd_tests.log`
and `test_summary.txt` to `DMBD/output/test_run/`. That directory is
git-ignored; pass `--output-dir` to choose another. `bash
DMBD/run_dmbd_tests.sh [DIR]` additionally renders an HTML report. Plain
discovery also works:

```bash
PYTHONPATH=DMBD MPLBACKEND=Agg python -m unittest discover -s DMBD/tests -t DMBD/tests -v
```

The MP4 tests need ffmpeg. Avoid writing new analyses over the tracked
[`DMBD/output/`](../DMBD/output/) archive.
