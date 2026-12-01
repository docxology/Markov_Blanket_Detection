# Discussion

## What the revision changes

The legacy heuristic estimated blanket membership reasonably at small
samples, but it did not improve with more data. Its role labels carried no
information: Proposition 2 shows its parent set is always empty, so every
neighbour was a "child". The revised detector estimates the quantity that
observational data identify (Proposition 1). Its blanket $F_1$ increases
with sample size, it orients only edges that the equivalence class
determines, and it reports the rest as undirected. Downstream, the
"sensory" and "action" labels in `CognitiveIdentification` are drawn only
from oriented parents and children, and unidentified neighbours are
returned as `unresolved` instead of being assigned arbitrarily.

The fixture study shows why these distinctions matter even for a
five-variable graph. A collider can be detected for the wrong reason.
Whether it is detected at all can depend on column order, because a
near-cancelling conditioning set passes the independence test. Using
order-independent collider rules removes that arbitrariness at a modest
computational cost.

## Why errors remain

Three sources of error persist in the benchmarks.

1. **A fixed significance level.** Each test has a fixed false-positive
   probability $\alpha$. False adjacencies, and the spurious colliders they
   create, therefore occur at a roughly constant rate however large $n$
   becomes. The consistency results for PC let $\alpha_n \to 0$ as $n$
   grows [@kalisch2007]. Section 5 supports lowering `alpha` with sample
   size: at $n = 2000$, $\alpha = 0.001$ cut reversed labels and overclaimed
   directions without losing blanket $F_1$. The detector makes no
   multiplicity adjustment and offers no false-discovery-rate control
   [@benjamini1995]. An empty 10-variable graph acquires at least one false
   edge 92% of the time at $\alpha = 0.05$, so role lists should be read as
   screening output rather than as calibrated discoveries.
2. **Near-unfaithfulness.** Random signed weights produce cancelling paths.
   The original cognitive fixture shows how severe this can be: an edge
   whose minimum partial correlation is 0.014 is invisible at any realistic
   sample size. This is the regime in which strong faithfulness fails
   [@uhler2013].
3. **Error propagation in orientation.** One wrong separating set or
   missing edge creates or destroys an unshielded triple, and Meek's rules
   propagate the consequence. Exact CPDAG recovery stays below one half even
   at $n = 2000$ in 10-variable graphs. Per-target roles are more reliable
   than the whole graph.

## Calibration and estimation

The calibration results separate what can be trusted from what cannot.

- **The test.** The revised Fisher-$z$ test is well calibrated for linear
  dependence, including under heavy-tailed or bounded noise. Its power is
  predictable, so the approximation in Section 3 can be used for
  sample-size planning. The legacy test's anti-conservatism with large
  conditioning sets would have inflated false edges exactly where the
  search conditions on many variables.
- **Coefficients.** Estimation adds little error once structure is right.
  When a parent set is identified and correct, coefficients reach oracle
  accuracy and nominal coverage. The practical limits are elsewhere: about
  four in ten nodes have an unidentifiable parent set in random sparse DAGs,
  and selected regressors leave intervals somewhat too narrow. For bounds
  over the equivalence class, IDA is the principled extension
  [@maathuis2009ida]. For valid intervals after selection, use the
  unrestricted regression or post-selection methods [@berk2013posi].

## Lagged structure

Conditioning on the rest of the past turns lag detection from a test of
association into a test of conditional dependence. In the VAR benchmarks
this kept precision at the level-$\alpha$ floor, whereas pairwise precision
fell as data accumulated. The calibration study isolates the cause. For
independent but persistent series, pairwise tests report false lags at up to
ten times the nominal rate, the spurious-regression effect
[@granger1974spurious], while past-conditioned tests stay near it. Three caveats apply.

- Contemporaneous effects are not conditioned on. A lagged "child" can
  therefore reflect a lagged effect transmitted through a contemporaneous
  link: $T_{t-1} \to T_t \to i_t$ makes $i_t$ depend on $T_{t-1}$ given the
  past.
- The conditioning set grows as $p \cdot L$. This reduces power for many
  variables or long lags, a problem that PCMCI's condition selection
  addresses [@runge2019]. The detector falls back to pairwise tests with a
  warning when the set is too large to test.
- Pooling slices assumes stationarity, and pairing rows by their order
  within slices assumes that row order identifies units.

## Scope

All tests assume linear dependence, no hidden common causes, and
exchangeable rows; Gaussianity matters less than linearity (Section 5). Non-Gaussian or nonlinear dependence calls for kernel or
other nonparametric conditional-independence tests. Latent confounding
calls for FCI-type methods [@spirtes2000]. Neither is implemented.

The gridworld pipeline needs a separate caution. Its internal, blanket, and
external maps come from a density-and-gradient heuristic in
`GridworldMarkovAnalyzer.infer_markov_blanket_partition`. That heuristic
does not call the statistical detector, so those images illustrate a
spatial segmentation rather than evidence about blanket detection.

The sensory, action, and internal-state vocabulary is a labelling
convention for graphical roles. It is not an estimate of the sensory,
active, internal, and external partition of the free-energy principle,
which is defined by the sparsity of a system's dynamics. The two notions
are easily conflated [@bruineberg2022; @raja2021], and whether such
partitions exist in general dynamics is contested [@biehl2021; @aguilera2022].

Finally, DMBD does not implement the dynamic Markov blanket detection of
@beck2025. That method infers time-varying role labels for microscopic
elements within a generative model, and its reference implementation is
pyDMBD [@pydmbd]. A useful next step would be to evaluate both approaches on
shared synthetic systems where the macroscopic object and its boundary are
known, such as the moving-Gaussian gridworld.
