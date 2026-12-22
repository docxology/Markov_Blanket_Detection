# Manuscript reference tables

The committed [reference JSON](manuscript/reference_results.json) contains
the configuration and the eleven summary tables below. The [reproduction
guide](manuscript/README.md#regenerate-the-results) gives the full command.
A full run writes each table as CSV under `output/data/`, alongside
`manuscript_results.json`. That full report includes the deterministic
fixtures, worked examples, environment versions, and runtime.

## Summary tables

The keys identify one row. `n` counts observations, `T` counts time
points, `cond_size` counts conditioning variables, and `n_vars` counts
variables. `config.static_sizes` lists the sample sizes and
`config.lag_lengths` lists the series lengths `T`. The lag benchmark
measures lag-one parents at every length. The configuration also records
graph and series dimensions, expected static graph degree, test level, number of
benchmark replicates per condition, cognitive fixture seed count, and
calibration grids and replication counts. Seed tuples below go to NumPy's
generator. Here `r` is the zero-based replicate index and the other
indices are zero-based positions in their respective experiment grids.

| Table | Key | Generator, seed and paper location |
| --- | --- | --- |
| `static_benchmark` | `n, method` | [Static benchmark](../DMBD/benchmarks/run_manuscript_analysis.py), `[n, r]`. [Structure recovery](manuscript/04_results.md#static-benchmark), Table 2 and Figure 2. |
| `lag_benchmark` | `T, method` | [Lag benchmark](../DMBD/benchmarks/run_manuscript_analysis.py), `[T, r, 1]`. [Lagged dependence](manuscript/04_results.md#lagged-dependence), Table 3 and Figure 3. |
| `ci_size` | `n, cond_size, test` | [CI test size](../DMBD/benchmarks/calibration.py), `[101, n, cond_size]` with successive draws. [Conditional-independence test](manuscript/05_calibration.md#the-conditional-independence-test). |
| `ci_robustness` | `scenario, n, cond_size` | [CI robustness](../DMBD/benchmarks/calibration.py), `[102, noise_index, cond_size]` or `[103, n]` for nonlinear confounding. [Conditional-independence test](manuscript/05_calibration.md#the-conditional-independence-test). |
| `ci_power` | `n, rho` | [CI test power](../DMBD/benchmarks/calibration.py), `[104, n, rho_index]` with successive draws. [Conditional-independence test](manuscript/05_calibration.md#the-conditional-independence-test). |
| `lag_calibration` | `T, phi, method` | [Lag calibration](../DMBD/benchmarks/calibration.py), `[105, T, phi_index, r]`. [Lagged tests](manuscript/05_calibration.md#lagged-tests-under-autocorrelation). |
| `structural_null` | `alpha` | [Structural null](../DMBD/benchmarks/calibration.py), `[106, alpha_index, r]`. [Detector calibration](manuscript/05_calibration.md#the-detector-as-a-whole). |
| `alpha_sweep` | `n, alpha` | [Alpha sweep](../DMBD/benchmarks/calibration.py), `[n, r]`, reusing the static graph draws. [Detector calibration](manuscript/05_calibration.md#the-detector-as-a-whole). |
| `noise_robustness` | `noise, link` | [Noise robustness](../DMBD/benchmarks/calibration.py), `[107, condition_index, r]`. [Detector calibration](manuscript/05_calibration.md#the-detector-as-a-whole), Table 4. |
| `static_recovery` | `n` | [Static recovery](../DMBD/benchmarks/recovery.py), `[n, r]`. [Parameter recovery](manuscript/05_calibration.md#parameter-recovery). |
| `lag_recovery` | `T, terms` | [Lag recovery](../DMBD/benchmarks/recovery.py), `[T, r, 1]`. [Parameter recovery](manuscript/05_calibration.md#parameter-recovery). |

## Metric fields

- **Structure.** The [scoring code](../DMBD/benchmarks/metrics.py) pools
  counts over targets and replicates before dividing. For either
  `blanket_*` membership or `lag_*` parents, precision is the correct
  fraction of reported members, recall is the recovered fraction of true
  members, F1 is their harmonic mean, and `*_exact` is the fraction of exact
  target sets. `identifiable_orientation_accuracy` is the correct-label
  fraction among recovered true neighbors whose directions are identifiable.
  `reversal_rate` is the reversed fraction of directed claims on recovered
  true neighbors. `unidentifiable_overclaim_rate` is the directed fraction
  among recovered true neighbors whose directions are unidentifiable.
  `cpdag_exact_rate` counts exact CPDAG matches per graph and is unavailable
  for the legacy method. `parent_labels` counts emitted parent labels.
  `seconds_per_graph` averages per-method runtime. `*_ci` gives an
  approximate 95% half-width, 1.96 times the sample standard error across
  finite per-replicate rates. Undefined metrics use JSON `null`.
- **Calibration.** `size_0.01` and `size_0.05` are rejection fractions
  at their named cutoffs, with `*_mcse` computed at the nominal cutoff
  using the simulated test count `reps`. `ks_uniform` is the
  Kolmogorov–Smirnov statistic against uniform p-values. The `scenario` or
  `test` label distinguishes the simulated noise/confounding case or
  method. `rho` is population partial correlation. `empirical_power` is
  the simulated rejection fraction at 0.05, its `mcse` uses the observed
  fraction, and `theoretical_power` is the Fisher-z approximation.
  `phi` is the simulated autoregressive coefficient. Lag
  `false_positive_rate` divides false cross-parent calls by ordered
  cross-variable `tests`. Its `mcse` uses nominal 0.05. Under the
  structural null, `false_edges_per_graph` averages undirected
  adjacencies, `false_edge_rate` divides by all possible pairs, and
  `graphs_with_any_false_edge` counts the fraction with at least one.
  `alpha` is the chosen significance threshold, and `noise` and
  `link` label the simulated data-generating condition.
- **Recovery.** `identified_rate` is the fraction of static targets
  whose parent set the estimator treats as identified.
  `correct_parent_set_rate` is the exact-parent fraction among those
  targets. `rmse_identified` uses the union of true and fitted terms, with
  missing coefficients treated as zero. `rmse_correct_sets` and
  `bias_correct_sets` summarize estimation errors on exactly recovered
  sets. `rmse_oracle` uses coefficients fitted on the true parent sets.
  The static `coverage_correct_sets` and `coverage_oracle` fractions
  use nominal 95% intervals in those same subsets. For lag recovery,
  `terms` selects detected parents or all regressors, `rmse` uses the
  union error, `coverage_all_terms` uses every fitted term, and
  `coverage_true_terms` uses fitted terms with nonzero true coefficients.
  `terms_per_row` averages fitted terms per target and replicate.

The driver matches a generated row to its reference key. It compares
eligible floating-point estimates against numeric reference values with
an absolute tolerance of 0.02 by default. It skips interval half-widths,
Monte Carlo standard errors, timings, and replication or test counts.
The separate fixture assertions check the deterministic and qualitative
claims reported by the full run.
