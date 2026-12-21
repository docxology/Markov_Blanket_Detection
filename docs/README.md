# DMBD documentation

- [Setup and input data](USAGE.md) covers installation, core inputs,
  role semantics (including `undirected`), detector options, assumptions,
  and verification.
- [Python API](api/README.md) describes imports, result keys and helper interfaces.
- [Worked examples](EXAMPLES.md) cover chain, fork, and collider
  identifiability, an action–perception loop, the autocorrelation pitfall,
  order sensitivity, the nonlinear failure mode, and effect estimation.
- [Synthetic data](SYNTHETIC_DATA.md) documents every generator, noise
  family, seed convention, and the studies built on them.
- [Gridworld guide](GRIDWORLD.md) describes the moving-Gaussian demonstration,
  command-line flags, and output layout.
- [Technical manuscript](manuscript/README.md) contains the canonical source:
  identifiability theory, fixture and benchmark results, and the
  one-command reproduction.
- [Documentation archive](archive/README.md) explains the earlier scope audit
  and links to current manuscript evidence.

The implementation lives in [DMBD](../DMBD/). The
[framework modules](../DMBD/framework/) contain the detector, partitioner,
and visualization utilities. The [analysis code](../DMBD/src/) provides
higher-level entry points, and the [benchmarks](../DMBD/benchmarks/)
regenerate the manuscript's results. The [changelog](../CHANGELOG.md)
records behaviour changes. [Historical outputs](../DMBD/output/) contain
earlier CSV, image, video, test, and report snapshots.
