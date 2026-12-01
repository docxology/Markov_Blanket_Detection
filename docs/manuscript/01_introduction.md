# Introduction

Markov blankets connect several literatures. In probabilistic reasoning,
a node's blanket is the smallest set of variables that shields it from
the rest of a graphical model [@pearl1988]. In causal discovery and
feature selection, local blanket discovery is a scalable route to
structure [@margaritis1999; @tsamardinos2003; @aliferis2010; @pellet2008].
In theoretical biology and neuroscience, blankets are invoked to
delimit persistent systems [@friston2013; @kirchhoff2018], and recent
work proposes to detect such boundaries, and the objects they enclose, from
data [@beck2025].

DMBD [@dmbdSoftware] is an open-source Python package that estimates
blankets and their parent, child, and spouse roles from numerical data. It
also handles time-indexed data through lagged representations, and it
provides a moving-Gaussian gridworld demonstration. An earlier version of
this manuscript examined the package's seeded test fixture. It found that
blanket membership matched the generating graph for every target while
role labels often did not, and it found that lagged tests never reported a
dependence. A community contribution (pull request 3) then fixed the lagged
indexing defect.

This revision explains and repairs the remaining discrepancies:

1. We make explicit which parts of a blanket observational data identify
   (Proposition 1). Membership is identifiable; a neighbour's direction is
   identifiable only if the CPDAG directs that edge.
2. We prove that the original orientation step was vacuous: it could never
   report a parent (Proposition 2).
3. We replace the detector with a PC-stable search and order-independent
   collider rules [@colombo2014; @ramsey2016maxp; @ramsey2006cpc]. It reports
   unidentified directions as undirected.
4. We condition lagged tests on the rest of the observed past, in the manner
   of Granger causality [@granger1969].
5. We quantify the old and new behaviour in seeded benchmarks. We also show
   that one former fixture was too close to unfaithful for any test-based
   method to pass.

Section 2 reviews the theory. Section 3 describes the detector,
fixtures, and benchmarks. Section 4 reports results, and Section 5 discusses
limitations, including how DMBD's graphical blankets differ from the
dynamical blankets of the free-energy principle.
