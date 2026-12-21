# Spectral Tensor Geometry round 4: independent audit

[Archived Gemini reply](gemini-round-4-reply.md) · [Round 3 results](spectral-tensor-geometry-round-3-results.md)

## Mean shadow: the general inequality is already proved

Karasev, Petrunin and Plakhov, [*An isoperimetric inequality for mean shadow*, arXiv:2606.10608v2](https://arxiv.org/html/2606.10608v2), Theorem 1.1 and Corollary 1.3, settle the inequality for compact and Borel sets, respectively. Their planar shadow is the average projection length, so our \(M\) is \(\pi/2\) times theirs. A disk of area \(a\) has average projection length \(2\sqrt{a/\pi}\), giving \(M(E)\ge\sqrt{\pi |E|}\). The disconnected case in Gemini's reply is therefore not an open literature problem.

For bounded connected sets, every projection is an interval with the same length as the projection of the closed convex hull \(H\). Thus \(M(E)=\operatorname{Perim}(H)/2\); the positive-area equality criterion is that \(H\) be a disk and \(|H\setminus E|=0\). The converse in the reply is too broad: a closed disk with an attached radial segment extending outside it is connected and agrees with a disk in area, but increases projection length on an open set of directions. Zero-area cases need a separate convention (a point yields equality). For tangent disks take closed disks; the same inequalities for open disks follow because the omitted endpoints do not change projected lengths. The two-disk calculation checks: for directional center separation \(s=d|\cos\theta|\), intersection length is \(\max(0,\min(2r_1,2r_2,r_1+r_2-s))\). It decreases in \(s\); for positive radii there is strict increase of mean union projection from any separation above tangency, by the positive-angular-measure partial-overlap interval. The tangent unit-disk value is \(\pi+2\).

## Discrete bridge: an exact consequence and its limitation

Let \(U_s\) be the union of closed convex hulls of the threshold-graph components, with all pairs at distance at most \(s\) joined. For almost every line, having a projected offset in one of those hull projections is equivalent to splitting that component, hence to separating an edge of length at most \(s\). Endpoint offsets and singleton projections have zero line measure. Thus \(F_X(s)=M(U_s)\) exactly and
\[
\kappa(X)\ge\sqrt\pi\int_0^\infty \frac{\sqrt{|U_s|}}{s^2}\,ds .
\]
This is unconditional, but it does not yield the conjectured sharp discrete constant. Raw hull areas can even vanish for every threshold of a collinear placement. One cannot count overlapping hull areas twice or substitute a single dominant scale from the multiscale bound.

The continuum functional itself now has a rigorous sharp lower bound for nonnegative Borel \(f=\sqrt\rho\in L^2\). Layer cake for \(\sup_{x\in L} f(x)\), the mean-shadow theorem on \(\{f>t\}\), and the integral triangle inequality in \(L^2\) give
\[
\int\sup_{x\in L} f(x)\,d\mu(L)
=\int_0^\infty M(\{f>t\})\,dt
\ge\sqrt\pi\int_0^\infty\sqrt{|\{f>t\}|}\,dt
\ge\sqrt\pi\|f\|_2.
\]
Use Lebesgue completion for the projected Borel level sets, or start with compact-level approximations. A constant times a disk indicator attains equality. This solves the proposed continuum variational lower bound, not a discrete liminf or a classification of all continuum equality cases.

**Weak empirical convergence does not control the discrete energy.** Take \(m\) unit triangular-lattice sites in growing disks and replace each site by an identical-oriented pair of length \(\eta=m^{-2}\) (for \(m\ge2\)). After rescaling to unit macroscopic radius the empirical distribution still tends to uniform area on a disk, as for the original lattice. Distinct bases are at distance at least one. Each pair has crossing mass \(\eta\); the two-segment bound from round 3 (apply at scale \(r=\eta\)) makes the sum of pairwise intersection masses \(O(m^2\eta^2)\). The first two terms of inclusion–exclusion give union mass at least \(m\eta-O(m^2\eta^2)\). Its lines have \(d_X(L)\le\eta\), so \(\kappa\ge m-O(1)\), whereas \(2m\) unpaired sites taken from a triangular lattice disk have \(\kappa=O(\sqrt m)\) with the same limiting empirical distribution. A discrete lower bound must cope with microscopic scales, not merely identify the macroscopic density.

## Rational certificates: existence versus synthesis

The warning about naive power verification is correct as a worst-case arithmetic-cost warning, not a lower bound on witness encoding or a proof that every log approximation needs a large denominator. A denominator can be short in binary while explicitly materializing the integer powers is exponential. The round 3 proof already permits a series verifier: range-reduce a positive rational argument to \(x\in[1,2]\), set \(u=(x-1)/(x+1)\), and truncate \(\log x=2\sum_{j\ge0}u^{2j+1}/(2j+1)\). After \(J\) terms the tail is bounded by \(2u^{2J+1}/((2J+1)(1-u^2))\), since \(u\le1/3\). Enclose \(\log 2\) the same way and divide using rational interval arithmetic. This gives polynomial bit-size verification in the unrestricted schema. Flow mixing must be accounted for in the force shrink: for \(w_\alpha=(1-\alpha)w^*+\alpha w_{\rm ref}\), \((1-\alpha)z^*\) is feasible at the mixed flow by concavity, and an additional shrink gives interior slack. A determinant bound only addresses bit lengths; membership in the support bodies after rounding is justified by the reserved slack and hemisphere-pair decomposition, not by determinant bounds alone.

Efficient synthesis is **not established** by the reply. Evaluating a support function is not itself an exact separation oracle for the scaled, entropy-coupled domain in the exact balance subspace. A weak-oracle reduction with precision, interior-radius bounds, and exact rational repair is still needed. No claim is made here about implementation compatibility or a release.

## Next round

[Self-contained round 5 prompt](gemini-round-5-prompt.md): attack the discrete bridge, rule out or exploit two scales, and audit certificate synthesis.
