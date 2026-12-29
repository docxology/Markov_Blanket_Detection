# Dynamic Markov Blanket Detection

DMBD is a Python and PyTorch package that estimates Markov blankets from
numerical data. A blanket is a target variable's parents, children, and the
other parents of its children. DMBD also estimates how blankets extend
across time lags. The repository includes synthetic test fixtures, seeded
benchmarks, a moving-Gaussian gridworld demonstration, and a reproducible
technical manuscript.

## What it estimates

- **Static blankets.** DMBD learns one graph for all variables. It uses
  Gaussian partial-correlation tests (Fisher *z*), the order-independent
  PC-stable skeleton search, collider orientation with a selectable rule
  (max-p by default), and Meek's rules. It then reads each target's blanket
  off that graph.
- **Honest roles.** Blanket membership is identifiable from observational
  data, but edge direction is identifiable only up to Markov equivalence.
  Neighbours whose direction the data do not determine are reported as
  `undirected` rather than guessed.
- **Lagged structure.** Time slices are stacked with their predecessors.
  Each lagged test conditions on the rest of the observed past
  (Granger-style), so autocorrelated drivers do not create spurious lags.
- **Effects.** Once a parent set is identified, structural and lag
  coefficients are estimated with standard errors and intervals.

```python
from framework.markov_blanket import MarkovBlanket
roles = MarkovBlanket(data).detect_roles(target_idx=2)
# {'parents': [...], 'children': [...], 'spouses': [...],
#  'undirected': [...], 'neighbors': [...], 'blanket': [...]}
```

## Development version 2026.12.29

Run `python DMBD/run_tests.py` to discover the current suite and report its
results. See [local verification](docs/USAGE.md#verify-locally) for the
command used in CI.

Version 0.2.0 replaced
a heuristic whose orientation step could never report a parent. The
[manuscript](docs/manuscript/README.md) quantifies the change with
40 static graph replicates at each of five sample sizes (200 total).
The [benchmark reference](docs/manuscript/reference_results.json) records
both studies:

- blanket *F*₁ rises from 0.81 to 0.93 as *n* grows from 100 to 2000, where
  the old heuristic stayed at 0.83–0.85;
- accuracy on identifiable orientations rises from 0.73 to 0.88, versus a
  fixed 0.50;
- lag-parent precision stays at 0.93–0.95, where pairwise tests fall to 0.61.

See the [changelog](CHANGELOG.md) for details and API notes.

## Documentation

- [Setup and usage](docs/USAGE.md): installation, inputs, role semantics,
  options, assumptions, and verification.
- [Worked examples](docs/EXAMPLES.md): small systems with known answers,
  including an action–perception loop whose internal states' lagged blanket
  is recovered exactly.
- [Synthetic data](docs/SYNTHETIC_DATA.md): the generators, noise families
  and seeds behind every benchmark.
- [Gridworld guide](docs/GRIDWORLD.md): the simulator, its command-line flags,
  and what its spatial partition does and does not show.
- [Technical manuscript](docs/manuscript/README.md): theory (identifiability
  propositions), methods, fixture and benchmark results, limitations, and the
  one-command reproduction.
- [Reference results guide](docs/REFERENCE_RESULTS.md): table fields,
  seeds and comparison scope.
- [Archived analysis outputs](DMBD/output/): historical runs, kept unchanged.

## Acknowledgments

Albert Lie ([@albertlieyingadrian](https://github.com/albertlieyingadrian))
diagnosed and fixed the lagged-index defect that left every `lag_1` blanket
empty ([pull request 3](https://github.com/docxology/Markov_Blanket_Detection/pull/3)).
The past-conditioned lagged tests in v0.2.0 build directly on that fix.

The project was built independently and inspired by
[pyDMBD](https://github.com/bayesianempirimancer/pyDMBD) and Beck and
Ramstead's [Dynamic Markov Blanket Detection for Macroscopic Physics
Discovery](https://arxiv.org/abs/2502.21217). DMBD implements test-based
graphical blankets, not their generative-model algorithm.

Use [CITATION.cff](CITATION.cff) to cite the software and
[LICENSE.md](LICENSE.md) for the license terms (CC BY-NC-SA 4.0).
