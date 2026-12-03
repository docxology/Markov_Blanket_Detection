# Structure recovery

## Static fixture

Both detectors recover every blanket in the static fixture, but only the
revised detector also recovers the equivalence class (Table 1, Figure 1).
The legacy heuristic labels all neighbours as children, as Proposition 2
requires. Its two exact role matches are $X_4$ (empty blanket) and $X_0$,
whose true neighbours happen to be children. It reverses four labels: $X_0$
is called a child of $X_1$ and of $X_2$, and $X_1$ and $X_2$ are called
children of $X_3$. The revised detector orients the collider
$X_1 \to X_3 \leftarrow X_2$, which is identifiable, and leaves $X_0 - X_1$ and
$X_0 - X_2$ undirected, which are not. Its roles therefore match the CPDAG for
all five targets, with no reversed labels. Learning the graph took 68
conditional-independence tests.

| Static fixture ($n = 100$, 5 targets) | Legacy | Revised |
| --- | ---: | ---: |
| Blanket equals the DAG blanket | 5 | 5 |
| Roles equal the generating DAG's | 2 | 2 |
| Roles equal the identifiable (CPDAG) roles | 1 | 5 |
| Labels pointing against the true direction | 4 | 0 |

: Table 1. Fixture agreement. A target counts once per row.

![Figure 1. Blanket roles in the static fixture. Rows are targets and columns are blanket members. Panels show the generating DAG, the roles identifiable from observational data, the legacy heuristic, and the revised detector.](../../output/figures/fixture_roles.png)

**Order dependence.** The orientation at $X_3$ rests on a near-cancellation.
Conditioning on the common child $X_3$ induces a negative association between
$X_1$ and $X_2$, which nearly offsets the positive association they inherit
from $X_0$. The population partial correlation of $X_1$ and $X_2$ given $X_3$
is 0.080. In the sample, $X_1 \perp X_2 \mid X_3$ is therefore accepted
($p = 0.076$), alongside the correct separating set $\{X_0\}$ ($p = 0.744$).
With the classic first-found separating set, the 120 column orders of the
fixture produce two different CPDAGs. With the max-p, majority, or
conservative rule, every order produces the same CPDAG.

## Cognitive fixture

The earlier cognitive fixture used two fully crossed layers with
near-deterministic noise (0.1–0.2). In its implied population, the smallest
absolute partial correlation of each true edge over all conditioning sets is
0.014 for $X_1 - X_2$, 0.036 for $X_0 - X_3$, 0.059 for $X_2 - X_5$, and
0.095 for $X_3 - X_4$. The two-sided Fisher-$z$ approximation at
$\alpha = 0.05$ puts half power for the weakest edge at about 20,000
observations, and 80% power at about 40,000. At $n = 200$, the test has
little power to detect that edge, making the original fixture's assertions
unreliable. The replacement fixture's weakest edge has
a minimum partial correlation of 0.306. At its seed, the detector returns
exactly the designed roles for $X_2$: sensory $\{X_0, X_1\}$, action
$\{X_4, X_5\}$, and internal state $\{X_3\}$. Elsewhere in the graph it adds
one spurious edge, $X_1 - X_4$, a level-$\alpha$ false positive. Across 300
independent seeds, $X_2$'s roles are exact in 96% of runs.

## Static benchmark

Figure 2 and Table 2 summarize 200 random DAGs (40 per sample size).

- **Blanket membership.** The legacy heuristic's $F_1$ does not improve with
  data (0.832 at $n = 100$, 0.831 at $n = 2000$). Its precision falls from
  0.824 to 0.727 as weak indirect dependencies become significant. The
  PC-stable variants improve steadily, reaching $F_1$ 0.93 and exact blankets
  for 77.5% to 78.5% of targets at $n = 2000$. At $n = 100$, the legacy heuristic has
  the highest $F_1$ (0.832 versus 0.811 for max-p, within overlapping
  intervals) because its recall is higher. The revised detector trades
  recall for precision (0.930 versus 0.824).
- **Orientation.** The legacy heuristic is right on exactly half of the
  identifiable edges at every $n$. It asserts a direction on every
  unidentifiable edge, and half of its directed labels are reversed. The
  max-p rule raises identifiable-edge accuracy from 0.73 ($n = 100$) to 0.88
  ($n = 2000$). It reverses 8.4% of directed labels at $n = 2000$.
- **Collider rules.** The order-independent rules (max-p, majority,
  conservative) beat the classic first-found separating set on every
  orientation metric. Among themselves they are statistically
  indistinguishable at most sample sizes. Majority has the lowest (or tied lowest)
  overclaim and reversal rates for $n \ge 250$, and max-p has the best
  identifiable-edge accuracy at $n = 100$ and $n = 2000$.
- **Persistent error.** Under the order-independent rules, 13.4% to 24.4% of
  unidentifiable edges still receive a direction (33% to 43.4% under the
  first separating set), and this rate does not shrink with $n$. Exact CPDAG
  recovery stays at or below 45%.

| $n$ | Method | Blanket $F_1$ | Exact blankets | Correct direction (identifiable) | Direction on unidentifiable | Reversed | Exact CPDAG |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Legacy | 0.832 | 0.5075 | 0.500 | 1.000 | 0.500 | — |
| 100 | First sepset | 0.755 | 0.4425 | 0.652 | 0.330 | 0.338 | 0.150 |
| 100 | Max-p | 0.811 | 0.5575 | 0.729 | 0.230 | 0.198 | 0.200 |
| 100 | Majority | 0.808 | 0.56 | 0.705 | 0.230 | 0.209 | 0.200 |
| 100 | Conservative | 0.806 | 0.5525 | 0.609 | 0.210 | 0.197 | 0.150 |
| 500 | Legacy | 0.844 | 0.5025 | 0.500 | 1.000 | 0.500 | — |
| 500 | First sepset | 0.854 | 0.575 | 0.757 | 0.402 | 0.254 | 0.225 |
| 500 | Max-p | 0.904 | 0.685 | 0.834 | 0.244 | 0.157 | 0.300 |
| 500 | Majority | 0.917 | 0.72 | 0.877 | 0.134 | 0.093 | 0.325 |
| 500 | Conservative | 0.916 | 0.7125 | 0.855 | 0.173 | 0.112 | 0.300 |
| 2000 | Legacy | 0.831 | 0.5625 | 0.500 | 1.000 | 0.500 | — |
| 2000 | First sepset | 0.902 | 0.71 | 0.785 | 0.387 | 0.176 | 0.350 |
| 2000 | Max-p | 0.932 | 0.775 | 0.879 | 0.234 | 0.084 | 0.400 |
| 2000 | Majority | 0.936 | 0.785 | 0.861 | 0.161 | 0.055 | 0.450 |
| 2000 | Conservative | 0.933 | 0.775 | 0.857 | 0.226 | 0.083 | 0.425 |

: Table 2. Static benchmark (10 variables, expected degree 2, 40 DAGs per row). Rates are micro-averaged. The exact-blanket column gives the observed fractions. The full table, including $n = 250$ and $n = 1000$ and 95% intervals, is written to `output/data/static_benchmark.csv`.

![Figure 2. Static benchmark. Means with 95% intervals over 40 random DAGs per sample size. Left: blanket membership $F_1$. Centre: share of identifiable edges given the correct direction. Right: share of unidentifiable edges given a direction anyway.](../../output/figures/static_benchmark.png)

Learning a 10-variable graph and reading off all ten blankets took 0.02–0.05
seconds with PC-stable (the re-testing collider rules cost about twice the
first-sepset rule). The per-target legacy heuristic took 0.21–0.30
seconds.

## Lagged dependence

In the dynamic fixture, which has no temporal dependence, neither lagged
mode reports a lag member for any of the five targets. The stacked matrix
has 80 rows and 10 columns. In the example from pull request 3, $y_t$ is
driven by $x_{t-1}$ and $x$ is autocorrelated. Before that fix the lag-1
parents of $y$ were always empty. Pairwise tests return $\{x, y\}$, and
past-conditioned tests return $\{x\}$, because $y_{t-1}$ carries no
information about $y_t$ once $x_{t-1}$ is known.

Across 200 random VAR(1) models (Table 3, Figure 3), both modes reach
recall near 1 for $T \ge 250$. Their precision behaves differently with
more data. The precision of pairwise tests falls from 0.78 at $T = 100$
to 0.61 at $T = 2000$, as associations inherited through autocorrelated
drivers become significant. The precision of past-conditioned tests stays
at 0.93–0.95, the level expected from level-$\alpha$ false positives alone.
The fraction of targets with an exactly recovered parent set rises from
0.77 at $T = 100$ to 0.86–0.89 for $T \ge 500$ under past conditioning, and
falls from 0.47 to 0.24 under pairwise tests.

| $T$ | Pairwise precision | Pairwise recall | Past precision | Past recall | Pairwise exact | Past exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.777 | 0.939 | 0.950 | 0.929 | 0.465 | 0.770 |
| 250 | 0.703 | 0.995 | 0.934 | 0.990 | 0.435 | 0.850 |
| 500 | 0.666 | 0.990 | 0.948 | 1.000 | 0.300 | 0.885 |
| 1000 | 0.633 | 1.000 | 0.933 | 1.000 | 0.260 | 0.855 |
| 2000 | 0.606 | 1.000 | 0.930 | 1.000 | 0.235 | 0.860 |

: Table 3. Lag-1 parent recovery in five-variable VAR(1) models (40 per row).

![Figure 3. Lagged benchmark. Means with 95% intervals over 40 random VAR(1) models per series length. Left: lag-1 parent precision. Right: recall.](../../output/figures/lag_benchmark.png)
