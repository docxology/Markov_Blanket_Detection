# Reproducibility

Every number, table, and figure in this manuscript is produced by
`DMBD/benchmarks/run_manuscript_analysis.py`. The script reuses the seeded
test fixtures in `DMBD/tests/` and seeds every benchmark replicate from its
condition (for example, `numpy.random.default_rng([n, r])`). It writes
`output/data/manuscript_results.json`, two CSV tables, and the three
figures.

The script asserts the deterministic fixture statements in Sections 3 and 4.
These include the agreement counts in Table 1, the order-sensitivity counts,
the reproduction from pull request 3, and the fact that the legacy heuristic
produced no parent labels across all 200 benchmark graphs.

`docs/manuscript/reference_results.json` records the benchmark summaries
behind Tables 2 and 3. Running the script with `--compare` against that file
checks a fresh run within a tolerance of 0.02 per rate. Timings are excluded
from the comparison. The full run takes under two minutes on one CPU core.

The package's unit tests run with
`python DMBD/run_tests.py` and cover the detector, the lagged tests, the
collider rules, Meek's rules, the statistical helpers, and the analysis
utilities. Section-by-section build instructions are in
`docs/manuscript/README.md`. The manuscript build writes only to `output/`
and never modifies the historical analysis archive in `DMBD/output/`.

# Acknowledgments

Albert Lie diagnosed and fixed the lagged-index defect in the dynamic
detector (pull request 3). That fix is the basis of the lagged analysis
reported here.
