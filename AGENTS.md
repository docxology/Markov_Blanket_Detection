# AGENTS.md — `Markov_Blanket_Detection`

**What this is:** Real directory (not a symlink) in the ActiveInference lane,
hosting **DMBD — Dynamic Markov Blanket Detection**: a PyTorch framework for
detecting and analyzing Markov blankets in dynamic systems, extending static
Markov-blanket detection to temporal dependencies and their evolution over
time. Written from scratch (March 2025), inspired by
[pyDMBD](https://github.com/bayesianempirimancer/pyDMBD) and Beck & Ramstead,
*Dynamic Markov Blanket Detection for Macroscopic Physics Discovery*
([arXiv:2502.21217](https://arxiv.org/abs/2502.21217)).

Verified against disk 2026-08-31 (`ls`, repo `README.md`, `git remote -v`).

## Layout

- `DMBD/framework/` — detector (`markov_blanket.py`: PC-stable skeleton,
  collider rules, Meek rules, past-conditioned lagged tests), partitioning,
  descriptive labelling, visualization.
- `DMBD/src/` — `DMBDAnalyzer`, examples, gridworld simulator and analyzer.
- `DMBD/benchmarks/` — synthetic generators (`synthetic.py`), metrics,
  frozen legacy heuristic, `calibration.py`, `recovery.py`,
  `worked_examples.py`, and `run_manuscript_analysis.py` (regenerates every
  manuscript number and figure).
- `DMBD/framework/estimation.py` — OLS coefficient estimation used by
  `estimate_parent_coefficients` / `estimate_lag_coefficients`.
- `DMBD/tests/` — 105 unittest cases; `DMBD/output/` — historical archive (do
  not overwrite; fresh test runs go to git-ignored `DMBD/output/test_run/`).
- `docs/` — usage, worked examples (`EXAMPLES.md`), synthetic data
  (`SYNTHETIC_DATA.md`), gridworld guide, manuscript (`docs/manuscript/`,
  preview via `render_preview.sh`).
- `README.md`, `CHANGELOG.md`, `CITATION.cff`, `LICENSE.md`, `TODO.md`,
  `.github/workflows/tests.yml`, `AGENTS.md` (this file).

## Gotchas

- Despite living under a `projects/ongoing/` lane mirror, **this directory is
  its own git repository** (remote
  `github.com/docxology/Markov_Blanket_Detection`, branch `main` — verified
  2026-08-31 with `git remote -v`). It is NOT covered by the parent
  checkout's gitignore; commit and push here directly. (Earlier note claiming
  "never committed" was wrong; superseded 2026-08-31.)
- Parent standard: see `../../AGENTS.md` (ActiveInference lane root).
- Underscore name (`Markov_Blanket_Detection`), unlike hyphenated siblings such
  as `cognitive-engine`; copy names exactly.
- Repo payload (source, tests, fixtures) is out of scope for doc passes; edit
  only this file and `README.md` when improving lane documentation.

## Agent quick reference

- **Backlog (canonical):** `TODO.md` — add findings there, one line each.
- **Run tests:** `python DMBD/run_tests.py` from any directory (needs the
  `DMBD/.venv` environment from the [setup guide](docs/USAGE.md); ffmpeg for
  the MP4 tests). Verified 2026-12-23: 105 tests, 0 failures.
- **Regenerate manuscript numbers:** `PYTHONPATH=DMBD python
  DMBD/benchmarks/run_manuscript_analysis.py --compare docs/manuscript/reference_results.json`
  (~3 min; asserts fixture, example and calibration claims; compares 11 tables within 0.02).
- **Semantics to preserve:** blanket membership is identifiable, edge
  direction only up to Markov equivalence; never "fix" a test by asserting an
  orientation the CPDAG leaves undirected.
- **Gridworld demo:** see the [gridworld guide](docs/GRIDWORLD.md).
- **Manuscript:** see the [canonical source and build guide](docs/manuscript/README.md).
- **Doc rules:** factual claims must trace to a file on disk; if
  unverifiable, write "Not documented in repo — needs owner input".
