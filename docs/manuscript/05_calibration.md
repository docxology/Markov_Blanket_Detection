# Calibration and parameter recovery

## The conditional-independence test

**Size.** Under the null, the revised test rejects at its nominal rate in all
24 combinations of sample size $n \in \{30, 60, 120, 500\}$ and
conditioning-set size $|S| \le 20$ (Figure 4, left). Its rejection rate at
$\alpha = 0.05$ ranges from 0.043 to 0.061, and at $\alpha = 0.01$ from
0.008 to 0.014. The Monte Carlo standard error is about 0.005 at 2000
replicates. The Kolmogorov–Smirnov distance of its $p$-values from uniform
never exceeds 0.035.

The legacy residual test drifts as $|S|$ grows relative to $n$. Regressing
on $S$ removes $|S|$ residual degrees of freedom, but the subsequent Pearson
test still assumes $n - 2$. At $n = 30$ its size is 0.076 for $|S| = 5$,
0.125 for $|S| = 10$, and 0.306 for $|S| = 20$ (0.176 at $\alpha = 0.01$).
At $n = 60$ and $|S| = 20$ it is 0.112. By $n = 500$ the two tests agree.
The anti-conservative regime is exactly where a structure search operates:
large conditioning sets at modest sample sizes.

**Robustness.** With independent Student-$t_3$, uniform, or Laplace noise
($n = 100$, $|S| \in \{0, 5\}$), the size stays between 0.037 and 0.060.
For linear relations, Fisher's $z$ is insensitive to the shape of the noise.
Nonlinear confounding is a different matter. When $X = Z^2 + e$ and
$Y = Z^2 + e'$, so that $X \perp Y \mid Z$ holds exactly, the test rejects
in 100% of 500 datasets at each of $n = 50$, 100, and 500. No partial
correlation can remove a dependence carried by $Z^2$.

**Power.** At $|S| = 2$, empirical power agrees with the Fisher-$z$
approximation of Section 3 to within 0.019 across all 24 combinations of
$\rho$ and $n$ (Figure 4, centre). The approximation therefore gives usable
sample-size guidance. It gives 88.7% power at $\rho = 0.2$ with $n = 250$
and 88.6% at $\rho = 0.1$ with $n = 1000$.

![Figure 4. Calibration. Left: null rejection rate of the revised and legacy tests against conditioning-set size. Centre: simulated power (markers) against the Fisher-$z$ approximation (lines). Right: rate of falsely reported lag parents for independent AR(1) series against their autocorrelation. Bars are 95% Monte Carlo intervals.](../../output/figures/calibration.png)

## Lagged tests under autocorrelation

For independent AR(1) series, any reported cross-lag parent is false
(Figure 4, right; 1200 tests per cell). Pairwise tests start near the
nominal rate for white noise (0.061 at $T = 100$, 0.055 at $T = 500$), but
their false-positive rate climbs with autocorrelation. At $\phi = 0.6$ it
reaches 0.152 ($T = 100$) and 0.185 ($T = 500$); at $\phi = 0.9$, 0.495 and
0.517. This is the spurious-regression effect: the sample cross-correlation
of two independent persistent series varies far more than $1/T$ suggests,
and more data does not fix it [@granger1974spurious]. Past-conditioned tests
stay between 0.050 and 0.067 in every cell but one. That exception, 0.104
at $T = 100$ and $\phi = 0.9$, is the small-sample distortion of nearly
non-stationary series.

## The detector as a whole

**Empty graphs.** With 10 independent variables and $n = 500$, the
fraction of the 45 variable pairs falsely reported as adjacent was 0.0004,
0.0087, 0.0447, and 0.0918 at $\alpha = 0.001$, 0.01, 0.05, and 0.1
(Figure 5, right). The skeleton search is therefore conservative relative
to $\alpha$: an edge survives only if every one of its tests rejects. Still,
at $\alpha = 0.05$, 92% of empty graphs contained at least one false edge,
because the per-pair rate is multiplied across all pairs.

**Choice of $\alpha$.** On the static benchmark's graphs (Figure 5), the
best level depends on the sample size.

- At $n = 250$, $\alpha = 0.01$ ties $\alpha = 0.05$ on blanket $F_1$
  (0.871) and gives the best identifiable-edge accuracy (0.840 versus 0.805).
  $\alpha = 0.001$ costs recall (0.726).
- At $n = 2000$, $F_1$ is flat between 0.928 and 0.932 for
  $\alpha \le 0.05$. Lowering $\alpha$ from 0.05 to 0.001 reduces reversed
  labels from 8.4% to 6.9%, and directions asserted on unidentifiable edges
  from 23.4% to 14.9%.
- $\alpha = 0.1$ gives the lowest precision and the most reversed and
  overclaimed directions at both sizes.

These results support the advice in Section 7: lower $\alpha$ as $n$ grows.

![Figure 5. Effect of the significance level. Blanket precision, blanket recall, and identifiable-edge accuracy against $\alpha$ on the static benchmark's graphs at $n = 250$ and $n = 2000$ (40 graphs each). Right: false-edge rate on empty 10-variable graphs ($n = 500$, 100 graphs per level), with the line rate $= \alpha$.](../../output/figures/alpha_sweep.png)

**Violated assumptions.** At $n = 1000$ (40 new graphs per condition),
blanket $F_1$ was 0.909 with Gaussian noise, 0.909 with $t_3$, 0.903 with
uniform, and 0.937 with Laplace noise. A $\tanh$ link gave 0.904. Membership
is therefore robust to these departures. Orientation is less so. The rate of
directions asserted on unidentifiable edges ranged from 0.107 ($t_3$) to
0.321 (uniform), against 0.234 for Gaussian noise, and reached 0.504 with
the $\tanh$ link. Saturating links distort the separating-set evidence that
collider decisions rely on.

| Noise | Link | Blanket $F_1$ | Exact blankets | Correct direction (identifiable) | Direction on unidentifiable |
| --- | --- | ---: | ---: | ---: | ---: |
| Gaussian | linear | 0.909 | 0.68 | 0.850 | 0.234 |
| Student $t_3$ | linear | 0.909 | 0.7175 | 0.854 | 0.107 |
| Uniform | linear | 0.903 | 0.625 | 0.840 | 0.321 |
| Laplace | linear | 0.937 | 0.8025 | 0.892 | 0.109 |
| Gaussian | $\tanh$ | 0.904 | 0.6475 | 0.867 | 0.504 |

: Table 4. Robustness of the detector at $n = 1000$ (40 random 10-variable DAGs per row). The exact-blanket column gives the observed fractions from `output/data/noise_robustness.csv`.

## Parameter recovery

**Static coefficients.** A node's structural coefficients are estimable only
when its parent set is identified, and that holds for 56–59% of nodes at
every sample size (Figure 6, right). The rest have at least one unoriented
edge. Among identified nodes, the detected parent set is exactly right for
68.6% to 71.6% at $n \le 1000$ and 81.5% at $n = 2000$ (`output/data/static_recovery.csv`).

When the parent set is right, the estimates match the oracle that regresses
on the true parents:

- RMSE falls from 0.080 to 0.023 as $n$ goes from 100 to 2000 (oracle:
  0.096 to 0.023);
- bias never exceeds 0.012 in absolute value;
- 95% intervals cover the true coefficient in 93.4–97.3% of cases (oracle:
  94.1–96.5%).

At small $n$ these nodes are slightly easier than average, because correct
selection is more likely when effects are strong. That is why their RMSE
there is below the oracle's.

Across all identified nodes, wrong parent sets dominate the error. Zero-filled
RMSE over the union of true and detected parents falls only from 0.44 to
0.29, because a missed parent or a mis-oriented child is an error of the
size of a whole coefficient. Effect estimation therefore inherits the
structure error of Section 4, not new estimation error.

**Lag coefficients.** Lagged edges are oriented by time, so every row is
estimable. Regressing on the detected lag parents gives an RMSE close to
that of the unrestricted VAR regression at $T \ge 250$ (0.021 versus 0.019
at $T = 2000$). At $T = 100$ it is worse (0.120 versus 0.089) because of
missed parents. Coverage shows the cost of selection:

- intervals for all selected terms cover 86.4–92.3% of the time, because a
  selected zero coefficient was selected for looking non-zero;
- intervals for truly non-zero terms cover 91.9–96.7%;
- the unrestricted regression, which involves no selection, covers
  94.3–96.4%.

This is the post-selection inference problem in miniature
[@leeb2005; @berk2013posi]. For calibrated intervals, use `terms='all'`.

![Figure 6. Parameter recovery. Left: coefficient RMSE for detected parents (all identified nodes, and only those with correct parent sets) and for the oracle. Centre: 95% interval coverage for static coefficients and VAR rows. Right: share of nodes whose parent set is identified, and share of those that are correct.](../../output/figures/parameter_recovery.png)
