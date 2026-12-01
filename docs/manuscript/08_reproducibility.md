# Reproducibility

Every number, table, and figure in this manuscript is produced by
`DMBD/benchmarks/run_manuscript_analysis.py`. The script reuses the seeded
test fixtures in `DMBD/tests/` and seeds every benchmark replicate and
calibration cell from its condition (for example,
`numpy.random.default_rng([n, r])`). It writes
`output/data/manuscript_results.json`, eleven CSV tables, and the seven
figures. The generators are documented in `docs/SYNTHETIC_DATA.md`, and the
worked examples in `docs/EXAMPLES.md`.

The script asserts the deterministic fixture statements in Sections 3 and 4.
These include the agreement counts in Table 1, the order-sensitivity counts,
the reproduction from pull request 3, the fact that the legacy heuristic
produced no parent labels across all 200 benchmark graphs, and every
worked-example result. Full runs also assert the qualitative calibration
findings of Section 5.

`docs/manuscript/reference_results.json` records every table behind
Sections 4 and 5. Running the script with `--compare` against that file
checks a fresh run within a tolerance of 0.02 per rate. Timings are excluded
from the comparison. The full run takes about three minutes on one CPU core.
`docs/manuscript/render_preview.sh` turns the sources into a self-contained
HTML file and, where Chrome or Chromium is installed, a PDF.

The package's unit tests run with
`python DMBD/run_tests.py` and cover the detector, the lagged tests, the
collider rules, Meek's rules, the statistical helpers, and the analysis
utilities. Section-by-section build instructions are in
`docs/manuscript/README.md`. The manuscript build writes only to `output/`
and never modifies the historical analysis archive in `DMBD/output/`.

# Acknowledgments {.unnumbered}

Albert Lie diagnosed and fixed the lagged-index defect in the dynamic
detector (pull request 3). That fix is the basis of the lagged analysis
reported here.
