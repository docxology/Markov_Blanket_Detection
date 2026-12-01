# Background

## Markov blankets in directed graphical models

Let $G$ be a directed acyclic graph (DAG) over variables $X_1,\dots,X_p$
and let $P$ be a distribution that is Markov to $G$. The Markov blanket of a
target $T$ in $G$ is

$$
\mathrm{MB}_G(T) = \mathrm{pa}(T) \cup \mathrm{ch}(T) \cup
\big(\mathrm{pa}(\mathrm{ch}(T)) \setminus \{T\}\big),
$$

the target's parents, its children, and the other parents of its children
(its *spouses*). Conditioning on $\mathrm{MB}_G(T)$ renders $T$ independent
of every remaining variable [@pearl1988]. The minimal set with that property
is the *Markov boundary*, which is unique when $P$ is strictly positive
[@pearl1988]. If $P$ is also *faithful* to $G$, so that every conditional
independence in $P$ is implied by d-separation in $G$, the Markov boundary
equals $\mathrm{MB}_G(T)$ [@pellet2008; @aliferis2010].

## What observational data identify

Two DAGs are Markov equivalent when they imply the same d-separations. They
then share a skeleton and the same *unshielded colliders* $A \to C \leftarrow B$
with $A$ and $B$ non-adjacent [@verma1990]. An equivalence class is
represented by its completed partially directed acyclic graph (CPDAG). In the
CPDAG, an edge is directed exactly when every member of the class orients it
the same way [@andersson1997]. Meek's rules R1–R4 complete the orientation
implied by the colliders; without background knowledge, R1–R3 suffice
[@meek1995]. Observational conditional-independence information determines
the CPDAG and no more [@spirtes2000; @peters2017].

The blanket itself is coarser than the CPDAG, which makes it a natural
target for observational inference.

**Proposition 1 (blanket identifiability).** Let $P$ be strictly positive
and faithful to $G$, with CPDAG $\mathcal{C}$. For every target $T$,
$\mathrm{MB}_G(T)$ is the same for all DAGs in the equivalence class, and

$$
\mathrm{MB}_G(T) = \mathrm{adj}_{\mathcal{C}}(T) \cup
\{S \notin \mathrm{adj}_{\mathcal{C}}(T) : T \to C \leftarrow S
\text{ in } \mathcal{C} \text{ for some } C\}.
$$

*Proof.* Every DAG $G'$ in the class is faithful to $P$, so
$\mathrm{MB}_{G'}(T)$ equals the unique Markov boundary of $T$ in $P$ and
does not depend on $G'$. Adjacencies are shared across the class. A spouse
$S$ that is not adjacent to $T$ forms the unshielded collider
$T \to C \leftarrow S$, which is common to the class and therefore directed
in $\mathcal{C}$. Conversely, an edge directed in $\mathcal{C}$ has that
direction in $G$, so such an $S$ is a co-parent in $G$. $\square$

Roles within the blanket are a different matter. Whether a neighbour is a
parent or a child is identified only when the corresponding CPDAG edge is
directed. A detector that always labels every neighbour as a parent or a
child must therefore guess on unidentifiable edges.

## Constraint-based search

Local algorithms such as Grow–Shrink [@margaritis1999] and IAMB
[@tsamardinos2003] estimate a Markov boundary directly from
conditional-independence tests. Their extensions also recover local causal
structure [@aliferis2010; @pellet2008]. The PC algorithm [@spirtes2000]
estimates the whole CPDAG. It removes an edge as soon as some conditioning
set drawn from current adjacencies separates the pair, records that
*separating set*, and orients unshielded triples by checking whether the
middle vertex lies in it. For Gaussian data, Fisher's $z$-transform of the
partial correlation gives the test [@fisher1921]. With this test PC is
uniformly consistent for sparse high-dimensional DAGs
[@kalisch2007], and it is implemented in standard toolkits
[@kalisch2012; @zheng2024causallearn]; see @glymour2019 for a review.

Classic PC depends on the order in which variables are visited. In finite
samples, that order can change the skeleton, the separating sets, and the
orientations. *PC-stable* removes the skeleton's order dependence by freezing
adjacency sets within each conditioning-set size [@colombo2014]. Orientation
remains order-dependent while it uses "the first separating set found".
Three remedies re-examine separating sets for each unshielded triple:

- the *conservative* rule, which orients a collider only when the middle
  vertex is in none of them [@ramsey2006cpc];
- the *majority* rule, which orients when it is in fewer than half
  [@colombo2014];
- the *max-p* rule, which consults the separating set with the largest
  $p$-value [@ramsey2016maxp].

## Faithfulness in finite samples

Faithfulness excludes exact cancellations between paths. In finite samples
the operative condition is stronger. Every dependence that the search relies
on must be large compared with sampling error, and nearly cancelling paths
violate this. @uhler2013 show that this *strong faithfulness* fails for a
non-negligible fraction of parameter space, more often in denser graphs.
Conditioning on a common child can induce an "explaining-away" dependence
that cancels a direct effect. Near-deterministic relations do the same. Both
make a true edge look absent.

## Time series

For multivariate time series, temporal order orients lagged edges. In a
stationary vector autoregression without hidden variables or contemporaneous
effects, $X^{(j)}_{t-1}$ is a parent of $X^{(i)}_t$ exactly when
$X^{(i)}_t$ depends on $X^{(j)}_{t-1}$ given the rest of the past. This is
Granger's criterion [@granger1969; @lutkepohl2005]. Conditioning on the past
removes associations that are inherited through autocorrelated drivers.
Methods such as PCMCI refine the conditioning sets for high-dimensional and
nonlinear series [@runge2019].

## Graphical and dynamical blankets

The free-energy principle (FEP) uses "Markov blanket" for the boundary of a
persistent system. In that usage, sensory and active states separate internal
from external states [@friston2013; @kirchhoff2018; @parr2022]. Formal
treatments define the partition from the sparsity of stochastic dynamics or
of stationary densities, not from a DAG [@dacosta2021; @friston2023].
Applications parcellate neural data on this basis [@friston2021parcels].
Critics argue that a graphical (Pearl) blanket, an inferential device
relative to a model, is often conflated with a physical boundary (Friston)
[@bruineberg2022; @raja2021]. They also argue that the stationary-density
construction does not guarantee such blankets in general dynamics
[@biehl2021; @aguilera2022].

@beck2025 address the dynamical problem directly. Their unsupervised
algorithm is fitted to a generative model by variational Bayesian
expectation maximization. It uses Bayesian attention to label each observed
microscopic element by its current role, as an internal or a boundary
element of a macroscopic object, and it also learns the macroscopic laws
governing the object's interaction with its environment. Because the labels
evolve over time, a detected object can move through a fixed medium or
exchange matter with its environment [@pydmbd]. DMBD shares that motivation and name
but implements the graphical, test-based notion. Its outputs describe
statistical blankets of measured variables and are not estimates of FEP
partitions or of the Beck–Ramstead model.
