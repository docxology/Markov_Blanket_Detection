# Agent guide for the DMBD technical manuscript

Start with the [manuscript index](README.md) and the [parent docs guide](../AGENTS.md).
Keep numbered sections in reading order. For the analysis scope, use the
[synthetic data guide](../SYNTHETIC_DATA.md) and the
[reproducibility section](08_reproducibility.md).

Trace quantitative claims on synthetic time series to the
[manuscript analysis script](../../DMBD/benchmarks/run_manuscript_analysis.py)
and [reference results](reference_results.json). Use the comparison documented
in the manuscript index after any change to figures or quantitative claims.
Keep claims about blanket membership and edge orientation consistent with the
identifiability and equivalence-class limits in the [discussion](07_discussion.md).

Use the manuscript index's pinned Template recipe for PDF and HTML. Stage the
generated figures in `output/figures/` first, then check Stage 04 and the
reports under `output/reports/`. The [preview script](render_preview.sh) is
available for local inspection of the manuscript.
