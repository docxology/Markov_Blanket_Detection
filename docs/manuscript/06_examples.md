# Worked examples

## Three-node motifs

Each motif has weights 0.8 and $n = 1000$ (Table 5). The chain and the fork
leave both of B's edges undirected, because $A \perp C \mid B$ holds in
either graph. B's coefficients are then reported as not identified. In the
collider, A and C are marginally independent but dependent given B. Both
edges are oriented, C enters A's blanket as a spouse, and B's equation is
estimated as $0.859 A + 0.825 C$ (true weights 0.8).

| Generating graph | Roles of B | Blanket of A | B's parent coefficients |
| --- | --- | --- | --- |
| chain $A \to B \to C$ | undirected: A, C | {B} | not identified |
| fork $A \leftarrow B \to C$ | undirected: A, C | {B} | not identified |
| collider $A \to B \leftarrow C$ | parents: A, C | {B, C} | A 0.859, C 0.825 |

: Table 5. What observational data identify in three-node motifs.

## An action–perception loop

In the VAR(1) ring external $\to$ sensory $\to$ internal $\to$ active
$\to$ external, with couplings 0.5 and self-loops 0.4 ($T = 2000$), the
detector reports exactly the designed lag-1 roles for every variable. For
the internal state:

- lag parents: sensory and itself;
- lag child: active;
- lag spouse: active, the other driver of active's next value.

Its lagged blanket, excluding itself, is therefore {sensory, active}, and the
external state lies outside it. Regressing each variable on its detected
lag parents recovers all eight non-zero coefficients to within 0.025
(Figure 7).

The contemporaneous blanket of the internal state, computed by treating rows
as independent, is also {sensory, active}. That agreement is a property of
this system, whose same-time associations are all inherited from the shared
past. It is not something the contemporaneous analysis guarantees for time
series.

The example realizes the sparse-coupling notion of a Markov blanket in the
free-energy literature [@friston2023; @kirchhoff2018] as a falsifiable
statistical statement: internal and external states are conditionally
independent across one step, given the blanket. It shows that the detector
can recover such a partition when one exists in a linear system. It does not
show that natural systems possess one [@aguilera2022; @bruineberg2022].

![Figure 7. Action–perception loop. Left: the true lag-1 coupling matrix. Right: coefficients estimated on the detected lag parents; blank cells were not selected. Rows are variables at time $t$ and columns at $t - 1$.](../../output/figures/sensorimotor_loop.png)

## A nonlinear failure

With $X = Z^2 + e$ and $Y = Z^2 + e'$ ($n = 1000$), the partial correlation
of $X$ and $Y$ given $Z$ is 0.857 ($z = 40.4$, so $p$ underflows to zero),
and the detector places $Y$ in $X$'s blanket. The calibration study (Section 5)
shows the test rejects conditional independence at every sample size it tested. Partial correlation answers a linear question, and when the
dependence is nonlinear the detector's blankets can contain spurious
members, no matter how much data is available.
