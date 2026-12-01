# DMBD technical manuscript

*Identifiable Markov Blanket Detection: equivalence classes,
order-independent collider rules, and past-conditioned lags in DMBD.*

The ordered Markdown files, [config.yaml](config.yaml),
[preamble.md](preamble.md) and [references.bib](references.bib) in this
directory form the canonical source:

| File | Content |
| --- | --- |
| [00_abstract.md](00_abstract.md) | Abstract |
| [01_introduction.md](01_introduction.md) | Motivation and contributions |
| [02_background.md](02_background.md) | Blankets, Markov equivalence, PC and collider rules, faithfulness, Granger, FEP blankets; Proposition 1 |
| [03_methods.md](03_methods.md) | Revised detector, lagged tests, legacy heuristic (Proposition 2), fixtures, benchmark design |
| [04_results.md](04_results.md) | Fixture, order-sensitivity, cognitive-fixture, static and lagged benchmark results |
| [05_discussion.md](05_discussion.md) | Interpretation, error sources, scope, relation to Beck and Ramstead |
| [06_reproducibility.md](06_reproducibility.md) | How every number is regenerated; acknowledgments |
| [99_references.md](99_references.md) | Bibliography placeholder |

Every quantity in the text comes from
[`DMBD/benchmarks/run_manuscript_analysis.py`](../../DMBD/benchmarks/run_manuscript_analysis.py).
[`reference_results.json`](reference_results.json) holds the benchmark
summaries that a fresh run is checked against. The bibliography was verified
on 2026-12-01 against PubMed, OpenAlex (Crossref-derived), arXiv, and the
JMLR, proceedings, and DBLP records. Earlier material is still available: the
[scope audit](../archive/manuscript_scope_audit.md), the
[historical outputs](../../DMBD/output/), and the previous fixture-only
manuscript in the git history.

## Regenerate the results

From the repository root, after the [setup steps](../USAGE.md):

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 PYTHONPATH=DMBD DMBD/.venv/bin/python \
  DMBD/benchmarks/run_manuscript_analysis.py --output-root output \
  --compare docs/manuscript/reference_results.json
```

The run takes about two minutes on one core. It writes
`output/data/manuscript_results.json`, `static_benchmark.csv` and
`lag_benchmark.csv`, plus `output/figures/fixture_roles.png`,
`static_benchmark.png` and `lag_benchmark.png`. It asserts the deterministic
fixture claims and exits non-zero if any benchmark rate differs from the
reference by more than 0.02. The `output/` directory is git-ignored.
`--quick` performs a short smoke run, and `--write-reference` refreshes the
reference after an intentional change.

## Render the PDF and HTML

Rendering uses [docxology/template](https://github.com/docxology/template),
pinned to commit `87704feae0a4490ef7dad9c931d268e8c30273c2`. Install Git, uv,
Pandoc `3.14`, and XeLaTeX following the
[template prerequisites](https://github.com/docxology/template/blob/87704feae0a4490ef7dad9c931d268e8c30273c2/docs/guides/startup-and-setup.md).
Then, from the repository root with the desired commit checked out:

```bash
dmbd_source="$(pwd -P)"
dmbd_commit="$(git rev-parse HEAD)"
render_workspace="$(mktemp -d)"
template_checkout="$render_workspace/template"
git clone https://github.com/docxology/template.git "$template_checkout"
git -C "$template_checkout" checkout --detach 87704feae0a4490ef7dad9c931d268e8c30273c2
mkdir -p "$template_checkout/projects/working"
git clone "$dmbd_source" "$template_checkout/projects/working/Markov_Blanket_Detection"
cd "$template_checkout/projects/working/Markov_Blanket_Detection"
git checkout --detach "$dmbd_commit"
uv venv --python 3.12 DMBD/.venv
uv pip install --python DMBD/.venv/bin/python \
  --index https://download.pytorch.org/whl/cpu \
  --index https://pypi.org/simple -e ./DMBD
MPLBACKEND=Agg OMP_NUM_THREADS=1 PYTHONPATH=DMBD DMBD/.venv/bin/python \
  DMBD/benchmarks/run_manuscript_analysis.py --output-root output \
  --compare docs/manuscript/reference_results.json
cd "$template_checkout"
uv sync --locked
uv run --no-sync python scripts/pipeline/stage_03_render.py --project working/Markov_Blanket_Detection
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project working/Markov_Blanket_Detection
```

The PDF and HTML appear under `output/pdf/` and `output/web/` of the working
project, and validation reports under `output/reports/`. Figures are
referenced as `../../output/figures/*.png` relative to this directory, so
they resolve once the analysis has been run. For a quick local preview
without the template, use Pandoc directly:

```bash
pandoc docs/manuscript/0*.md docs/manuscript/99_references.md \
  --citeproc --bibliography docs/manuscript/references.bib \
  --resource-path docs/manuscript --mathjax --standalone \
  -o output/manuscript.html
```
