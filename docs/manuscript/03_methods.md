# Methods

## The revised detector

`MarkovBlanket` in DMBD 0.2.0 implements the following procedure
[@dmbdSoftware].

**Conditional-independence test.** For variables $i, j$ and conditioning set
$S$, the partial correlation $r_{ij\cdot S}$ is read from the inverse of the
correlation sub-matrix over $\{i, j\} \cup S$:
$r = -\Omega_{12}/\sqrt{\Omega_{11}\Omega_{22}}$. The test statistic is
$z = \operatorname{artanh}(r)\sqrt{n - |S| - 3}$, which is approximately
standard normal under $H_0: \rho_{ij\cdot S} = 0$ [@fisher1921]. Independence
is accepted when the two-sided $p > \alpha$ ($\alpha = 0.05$ throughout). A
constant column gets zero correlation with every other column. A test with
fewer than one residual degree of freedom returns $p = 1$, so the data carry
no evidence against independence.

**Skeleton.** PC-stable [@colombo2014] starts from the complete graph. At
conditioning-set size $\ell = 0, 1, \dots$ it freezes every vertex's
adjacency set. It then removes edge $i - j$ when some $S$ of size $\ell$,
drawn from the frozen neighbours of $i$ or of $j$, renders the pair
independent, and records $S$. The search stops when no set of the next size
exists. An optional `max_cond_size` bounds $\ell$, which is always capped at
$n - 4$. The graph is learned once per dataset and shared by all targets.

**Orientation.** For each unshielded triple $i - k - j$, the collider rule
decides whether $i \to k \leftarrow j$:

- `sepset` consults the separating set recorded by the skeleton search
  (classic PC);
- `maxp` (default) re-tests every subset of the final neighbourhoods of
  $i$ and of $j$ and consults the separating set with the largest $p$-value
  [@ramsey2016maxp];
- `majority` orients the collider when $k$ is in fewer than half of the
  separating subsets [@colombo2014];
- `conservative` orients it when $k$ is in none of them
  [@ramsey2006cpc].

An edge proposed in both directions by different colliders stays undirected
and is reported as a conflict. Meek's rules R1–R3 then propagate
orientations [@meek1995].

**Roles.** From the estimated CPDAG, the detector reports for target $T$:

- `parents`: $j \to T$;
- `children`: $T \to j$;
- `undirected`: $T - j$, adjacent but with direction not identified;
- `spouses`: non-adjacent $S$ with $T \to C \leftarrow S$ for some oriented
  $C$;
- `blanket`: the union of these four sets.

By Proposition 1, this union is a consistent estimate of the blanket even
when some roles are not identified.

## Lagged dependence

`DynamicMarkovBlanket` groups rows that share a time stamp into slices.
Every slice must have the same number of rows, and rows are paired across
slices by their order within the slice. Each slice is then stacked with its
$L$ predecessors. Contemporaneous roles come from the pooled current slice.
For lag $k \le L$:

- $j$ is a lag-$k$ parent of $T$ when $T_t$ depends on $j_{t-k}$;
- $i \ne T$ is a lag-$k$ child when $i_t$ depends on $T_{t-k}$;
- $j \ne T$ is a lag-$k$ spouse when $j_{t-k}$ drives some lag-$k$ child.

Under the default `lag_conditioning='past'`, each of these tests conditions
on every other stacked past column. This is the Granger criterion
[@granger1969]. The previous behaviour, contributed in pull request 3 of the
repository, is retained as `lag_conditioning='pairwise'`. That contribution
fixed an earlier defect in which lagged column indices were routed to a test
that declared any index beyond the original variable count independent. When
the past contains too many columns for the sample size, the detector warns
and falls back to pairwise tests.

## The legacy heuristic

DMBD 0.1 estimated each target's blanket separately. It kept a neighbour
$i$ of $T$ when $T$ and $i$ were marginally dependent, stayed dependent
given every single other variable $k$, and stayed dependent given all
remaining variables. It labelled a kept neighbour a parent when some other
kept neighbour $j$ rendered it independent of $T$, and a child otherwise. A
frozen copy is in `DMBD/benchmarks/legacy.py`.

**Proposition 2.** The legacy heuristic never reports a parent.

*Proof.* A neighbour $i$ is kept only if $T \not\perp i \mid \{k\}$ for every
$k \notin \{T, i\}$. The parent criterion asks whether
$T \perp i \mid \{j\}$ for some kept neighbour $j \notin \{T, i\}$. This is
the same deterministic test, already answered "dependent" for every such
$k$. $\square$

Every legacy neighbour is therefore labelled a child, whatever the true
direction.

## Fixtures

The repository's seeded test fixtures provide the first evidence.

- **Static fixture.** $n = 100$ rows from $X_0 \to X_1$ (weight 0.7),
  $X_0 \to X_2$ (0.6), $X_1 \to X_3 \leftarrow X_2$ (0.5 each), with $X_4$
  independent (NumPy seed 42). In its CPDAG, the collider at $X_3$ is
  directed but the two edges at $X_0$ are not.
- **Cognitive fixture.** $n = 200$ rows from $X_0 \to X_2 \leftarrow X_1$,
  $X_2 \to X_4$ and $X_2 \to X_5 \leftarrow X_3$, all weights 0.8 and noise
  0.8. Every edge around $X_2$ is identifiable. The fixture replaces a fully
  crossed design that Section 4 shows to be effectively unfaithful.
- **Dynamic fixture.** Five time slices of 20 rows each, drawn independently
  from the static graph, so there is no temporal dependence.

## Benchmarks

**Static.** For each sample size $n \in \{100, 250, 500, 1000, 2000\}$ and
replicate $r = 1, \dots, 40$, a generator seeded with $(n, r)$:

- draws a 10-variable Erdős–Rényi DAG with expected degree 2, a random
  causal order, and edge weights uniform on $\pm[0.5, 1.0]$;
- simulates $n$ rows with unit Gaussian noise.

Five methods are scored on every target: the legacy heuristic and PC-stable
with each collider rule. The metrics are:

- blanket precision, recall and $F_1$ against $\mathrm{MB}_G(T)$,
  micro-averaged over targets and replicates;
- the fraction of targets whose blanket is exact;
- orientation accuracy on identifiable edges: among detected true neighbours
  whose CPDAG edge is directed, the share labelled with the correct
  direction;
- the overclaim rate: among detected true neighbours whose CPDAG edge is
  undirected, the share labelled as a parent or child anyway;
- the reversal rate: among directed labels on true neighbours, the share
  pointing the wrong way;
- the rate of exact CPDAG recovery.

**Lagged.** For series lengths $T \in \{100, 250, 500, 1000, 2000\}$ and 40
replicates, a seeded generator draws a stable five-variable VAR(1) model.
Each variable has a self-loop weight uniform on $[0.2, 0.5]$. Each
cross-effect is present with probability 0.25, with weight uniform on
$\pm[0.3, 0.6]$. The spectral radius is capped at 0.9, the noise is unit
Gaussian, and 200 burn-in steps are discarded. Pairwise and past-conditioned
lag-1 parents are scored for precision and recall against the true lag
matrix. Uncertainty bands are $\pm 1.96$ standard errors of per-replicate
values. Every quantity is produced by `DMBD/benchmarks/run_manuscript_analysis.py`.
