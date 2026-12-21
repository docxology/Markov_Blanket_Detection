# DMBD Python API

Install the distribution `dmbd` using the [setup guide](../USAGE.md).
The detector and its supporting classes are imported from `framework`.
Import the high-level analyzer from `src.dmbd_analyzer`.
[Package declaration](../../DMBD/pyproject.toml) · [Framework exports](../../DMBD/framework/__init__.py)

## Framework interfaces

| Interface | Use and return value |
| --- | --- |
| [`MarkovBlanket`](../../DMBD/framework/markov_blanket.py) | Learn a cached graph from numerical observations. `detect_roles` returns sorted role lists, `classify_nodes` adds the target and external partition, and `detect_blanket` returns the older three-list tuple of parents, children and spouses. |
| [`DynamicMarkovBlanket`](../../DMBD/framework/markov_blanket.py) | Build a pooled current graph and lagged tests. `detect_dynamic_blanket` returns `dynamic_components` and `dynamic_classifications`, each keyed by `current` and the configured lags. |
| [`DataPartitioning`](../../DMBD/framework/data_partitioning.py) | Slice the `internal`, `blanket` and `external` columns from a DataFrame or a CPU tensor that supports `.numpy()`. `partition_data` returns DataFrames by default and tensors with `return_tensors=True`. |
| [`CognitiveIdentification`](../../DMBD/framework/cognitive_identification.py) | Assign descriptive `sensory`, `action`, `internal_state`, `unresolved` and `below_threshold` labels. The temporal method returns those lists under each current or lag key. The strength threshold is Gaussian mutual information in nats. |
| [`MarkovBlanketVisualizer`](../../DMBD/framework/visualization.py) | Build Matplotlib figures for a blanket, descriptive structures, temporal labels, information flow or component summaries. The plot methods return a figure for the caller to display or save. |
| [`ROLE_KEYS` and `COLLIDER_RULES`](../../DMBD/framework/markov_blanket.py) | Tuples of the four component keys and the four supported collider rules. The summary keys `neighbors` and `blanket` used by `detect_roles` are separate from `ROLE_KEYS`. |

Both detectors take `target_idx` as a zero-based variable position.
`DynamicMarkovBlanket` defaults to `time_column=None`, so each row is a
successive time point and all columns are variables. To group rows into time
slices, set `time_column` to a column name or zero-based position in the
original DataFrame, or a zero-based column position in the original tensor.
The detector removes that column before numbering variables for target indices
and returned roles. Slices must have equal row counts, with rows paired by
within-slice order. Invalid detector options, nonfinite observation
values, insufficient time points and unequal slice sizes raise `ValueError`.
A target position outside the admitted variable range raises `IndexError`.
[Input and assumption details](../USAGE.md)

Static `detect_roles` includes `neighbors` (parents, children and undirected
neighbors) and `blanket` (neighbors plus spouses). Static `classify_nodes`
includes the blanket and individual component lists. The dynamic
`dynamic_components` blocks contain the four `ROLE_KEYS`. With
`current_only=True`, lag blocks stay present with empty role lists. A detector
configured with `lag=0` also emits an empty `lag_1` block.

For coefficient estimates, use `estimate_parent_coefficients` or
`estimate_lag_coefficients`. The static method signals an unoriented incident
edge with `identified=False`, a reason and an empty term list. The lagged method
accepts `terms="detected"` or `terms="all"` and requires `lag >= 1`. The
[estimation module](../../DMBD/framework/estimation.py) defines term fields and
interval calculation. [Worked examples](../EXAMPLES.md) · [Manuscript limits](../manuscript/07_discussion.md)

## Analyzer and examples

[`DMBDAnalyzer`](../../DMBD/src/dmbd_analyzer.py) builds the detector,
partitioner and labeler from a DataFrame, tensor or local CSV. Its static
and dynamic methods share the same detector and variable positions.
`detect_markov_blanket` returns component lists, `classifications`,
`strengths` and `blanket_size`. `detect_dynamic_markov_blanket` returns
the detector's two dynamic mappings directly.

`analyze_target(target_idx, threshold=0.1, dynamic=True)` returns
`markov_blanket`, `cognitive` and the shapes of `partitions` with optional
`dynamic_markov_blanket` and `temporal_cognitive` blocks.
`partition_data_by_markov_blanket` returns the actual DataFrames.
Use trusted pickle files with the analyzer's pickle loading methods.

The [synthetic-data guide](../SYNTHETIC_DATA.md) covers benchmark inputs, and
the [Gridworld guide](../GRIDWORLD.md) distinguishes the demonstration's
spatial heuristic from the statistical detector.
