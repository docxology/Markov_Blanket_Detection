# Changelog

## 0.2.0 — 2026-12-01

### Detector (`DMBD/framework/markov_blanket.py`)

- **Structure learning.** Each target is no longer screened with ad hoc
  single-variable tests. One graph is learned with the order-independent
  PC-stable skeleton search and cached for all targets.
- **Conditional-independence test.** The test is the Gaussian partial
  correlation, computed from the inverse correlation sub-matrix, with
  Fisher's *z* and `n - |S| - 3` degrees of freedom. The residual test it
  replaces used `n - 2`.
- **Orientation.** Unshielded colliders are oriented under a selectable
  `collider_rule`: `maxp` (default), `majority`, `conservative`, or `sepset`.
  Meek's rules R1–R3 then propagate orientations. Edges whose direction is
  not identifiable are reported as **`undirected`**. Conflicting collider
  evidence leaves an edge undirected and is recorded.
- **New API.**
  - `detect_roles()` returns `parents`, `children`, `spouses`, `undirected`,
    `neighbors` and `blanket`.
  - `classify_nodes()` gains `undirected`.
  - `learn_structure()` exposes the CPDAG, separating sets, conflicts,
    ambiguous triples, and test counts.
  - New constructor arguments: `max_cond_size` and `collider_rule`.
- **Behaviour change.** `detect_blanket()` still returns
  `(parents, children, spouses)`, but now lists only *oriented* roles. A
  neighbour whose direction is unidentified appears in `detect_roles()` or
  `classify_nodes()` under `undirected`. Use `blanket` for membership.
- **Lagged tests.** Building on the fix in [#3](https://github.com/docxology/Markov_Blanket_Detection/pull/3) (Albert Lie), each lagged test
  now conditions on every other past column (`lag_conditioning='past'`,
  Granger-style). `'pairwise'` keeps the #3 behaviour. Every lag up to `lag`
  is reported as `lag_k`. Unequal time slices, too few time points, and
  over-large conditioning sets are detected; the last falls back to pairwise
  tests with a warning.
- **Input validation.** Out-of-range indices and NaN or infinite data now
  raise errors; previously out-of-range indices were silently treated as
  independent. Constant columns no longer produce NaN correlations.
  Column-permuted DataFrames no longer crash tensor conversion.

### Analysis layer

- `DMBDAnalyzer`:
  - drops `time_column` from the static detector, the partitioner, and the
    cognitive labelling (it was previously treated as a variable);
  - shares one learned graph between them;
  - passes through `max_cond_size` and `lag_conditioning`;
  - reports `undirected`.
- `CognitiveIdentification`:
  - adds the `unresolved` (undirected neighbours) and `below_threshold` labels;
  - actually applies `threshold`, now defined as Gaussian mutual information
    in nats;
  - no longer adds a variable's infinite information about itself to the
    metrics;
  - documents its labels as a convention rather than an FEP partition.
- `DataPartitioning` uses local random generators instead of reseeding the
  global NumPy state, and no longer imports scikit-learn. The dependency is
  removed from the package metadata.
- Visualizations draw undirected neighbours as dashed edges without
  arrowheads and include them in component counts.
- The examples print `undirected` roles. The temporal example data now
  contain real lag-1 dependence.

### Tests and fixtures

- The static-fixture tests assert the identifiable equivalence class.
  Previously they asserted orientations that no observational method can
  recover. New tests cover:
  - collider and Meek-rule orientation;
  - order invariance, and the order dependence of the classic `sepset` rule;
  - the Fisher-*z* degrees of freedom;
  - partial correlation against residual regression;
  - Meek rules R1–R3;
  - lag conditioning, multiple lags, and small-sample fallback;
  - input validation.
- The cognitive fixture is replaced by a graph whose orientations are
  identifiable. The old fixture's `X1 - X2` edge had a minimum population
  partial correlation of 0.014, too small for any test at `n = 200`.
- 82 tests, all passing (including `test_benchmarks.py`, which checks Proposition 2); the 4 long-standing failures are resolved.

### Tooling

- `run_tests.py`:
  - discovers every test module (it previously skipped two);
  - works from any directory and honours `--output-dir`, writing to
    git-ignored `DMBD/output/test_run/`;
  - writes the summary that `generate_report.py --output-dir` consumes.
- `run_dmbd_tests.sh` is location-independent and propagates test failures.
- The gridworld runner:
  - `--skip-animation` now skips both MP4 files;
  - `--use-torch` defaults to on, and `--no-use-torch` turns it off;
  - the wrapper resolves a relative `--output-dir` against the caller's
    directory and accepts `--no-use-torch`.
- `src/analyze_results.py` (unreferenced; undeclared `cv2`/`PIL` imports; a
  `ZeroDivisionError` on single frames) is removed as superseded by
  `analyze_partition.py`.
- New `DMBD/benchmarks/` package: synthetic generators, metrics, a frozen
  copy of the legacy heuristic, and `run_manuscript_analysis.py`.
- GitHub Actions runs the test suite and a quick manuscript-analysis check.

### Documentation

- The manuscript is rewritten as a full study:
  - background with identifiability propositions;
  - methods, fixture, and benchmark results across 200 static graphs and
    200 VAR models;
  - limitations;
  - a verified 36-entry bibliography;
  - one-command reproduction checked against `reference_results.json`.
- README, usage, and gridworld guides are updated. The gridworld guide now
  states that its partition maps come from a spatial heuristic, not the
  statistical detector.

## 0.1.x

Initial framework: per-target heuristic blanket detection, dynamic stacking,
cognitive labelling, visualization, and the gridworld demonstration. [#3](https://github.com/docxology/Markov_Blanket_Detection/pull/3) fixed
lagged tests that always reported independence.
