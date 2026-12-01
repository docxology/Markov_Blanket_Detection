# Synthetic gridworld

The [simulator](../DMBD/src/gridworld_simulation.py) produces a time series
of cell activations from a Gaussian profile moving around a circle. The
[gridworld analyzer](../DMBD/src/gridworld_dmbd.py) turns those activations
into internal, blanket, and external scores per cell, and renders images and
animations of them.

**What the partition is.** The scores come from
`GridworldMarkovAnalyzer.infer_markov_blanket_partition`, a spatial
heuristic:

- high normalised activation, locally smoothed, scores as *internal*;
- the gradient magnitude of the activation scores as *blanket*;
- low activation scores as *external*.

No conditional-independence test is involved, so the maps illustrate a
segmentation of a known moving object. They are not output of the
statistical detector and are not evidence about blanket detection. The
statistical detector is available on the same data through
`GridworldMarkovAnalyzer.analyze_cell`, which calls `DMBDAnalyzer` with the
time column excluded.

## Generate a disposable analysis

Follow [local setup](USAGE.md) and activate the environment. Run from the
repository root:

```bash
gridworld_output="$(mktemp -d)"
MPLBACKEND=Agg OMP_NUM_THREADS=1 bash DMBD/run_gridworld_dmbd.sh \
  --grid-size 5 5 --time-points 3 --radius 2 --sigma 0.5 \
  --output-dir "$gridworld_output"
printf '%s\n' "$gridworld_output/report.html"
```

The wrapper runs [simulation and analysis](../DMBD/run_gridworld_analysis.py),
then builds [the HTML report](../DMBD/generate_gridworld_report.py). It works
from any directory and resolves a relative `--output-dir` against the
directory you call it from. Useful flags (see `--help` for all):

| Flag | Effect |
| --- | --- |
| `--skip-animation` | skip both MP4 files (no ffmpeg needed) |
| `--use-torch` / `--no-use-torch` | choose the tensor backend (default: PyTorch) |
| `--quick-mode` | 15×15 grid, 30 time points |
| `--include-raw-data` | embed the raw data in the report |

The standalone `run_gridworld_analysis.py` accepts the same flags.

A run writes simulation CSV, frame and video files under `simulation/`,
partition images and an animation under `analysis/`, plus `summary.txt` and
`report.html`. The [historical runs](../DMBD/output/) keep earlier parameter
choices, visualizations, and reports. Use a fresh output directory for
comparisons.

## Background

- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems*. Morgan Kaufmann.
- Friston, K. (2013). Life as we know it. *Journal of the Royal Society Interface*, 10(86), 20130475.
- Kirchhoff, M., Parr, T., Palacios, E., Friston, K., and Kiverstein, J. (2018).
  The Markov blankets of life: autonomy, active inference and the free energy principle.
  *Journal of the Royal Society Interface*, 15(138), 20170792.
- Bruineberg, J., Dołęga, K., Dewhurst, J., and Baltieri, M. (2022). The Emperor's New
  Markov Blankets. *Behavioral and Brain Sciences*, 45, e183.
- Beck, J., and Ramstead, M. J. D. (2025). Dynamic Markov blanket detection for
  macroscopic physics discovery. arXiv:2502.21217.
