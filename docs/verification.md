# Verification — Markov_Blanket_Detection

Run the standard library checks and the DMBD package tests:

```bash
python -m unittest discover -s tests -v
PYTHONPATH=DMBD MPLBACKEND=Agg python -m unittest discover -s DMBD/tests -t DMBD/tests -v
PYTHONPATH=DMBD python DMBD/benchmarks/run_manuscript_analysis.py --quick --output-root /tmp/markov-manuscript
```

The 10 DMBD test modules cover detector structure learning, collider/Meek orientation, lag conditioning, analyzer/partitioning, gridworld, benchmarks (Proposition 2), estimation, and visualization. CI (`.github/workflows/tests.yml`) installs the CPU PyTorch dependencies and runs the unittest suite plus the quick manuscript analysis. The standard contract is verified with the docxology `template_docxology_public` checker; manuscript metadata is in `docs/manuscript/config.yaml` and bibliography in `references.bib`.
