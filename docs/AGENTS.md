# Agent notes — Markov_Blanket_Detection/docs

- Everything code-related is under `DMBD/` (package `dmbd` per its
  `pyproject.toml`); root `README.md` is the overview entry point.
- `DMBD/output/` is a historical archive of generated output; do not treat
  it as source or overwrite it. Fresh outputs: `DMBD/output/test_run/` (tests)
  and `output/` at the repo root (manuscript build); both are git-ignored.
- Manuscript numbers must come from `DMBD/benchmarks/run_manuscript_analysis.py`
  and match `docs/manuscript/reference_results.json`.
- Factual claims added here must trace to `DMBD/` files (README, pyproject,
  framework modules). If unverifiable, write "Not documented in repo — needs
  owner input" instead of inventing content.
- `__pycache__/` and `*.egg-info/` are build artifacts (gitignored, not
  tracked); ignore them.
