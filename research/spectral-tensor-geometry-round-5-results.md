# Spectral Tensor Geometry round 5: independent audit

[Archived Gemini reply](gemini-round-5-reply.md) · [Round 4 results](spectral-tensor-geometry-round-4-results.md) · [Round 6 prompt](gemini-round-6-prompt.md)

## Thickening and packing

Let \(U_s\) be the union of the hulls of the non-singleton threshold components, and let \(c_s\) count those components. The union of the projected intervals has at most \(c_s\) intervals, so projecting the radius-\(r\) thickening adds at most \(2rc_s\) in each direction. Thus the mean-shadow theorem gives
\[
F_X(s)\ge \sqrt{\pi|U_s+B_r|}-\pi r c_s .
\]
This holds as an inequality, not an equality. Centers from \(V_s\) with pairwise distances at least \(s\) can be used with radius \(s/2\): tangent disk interiors already suffice. In particular at the minimum distance a triangular lattice does not force the loss of two thirds of the sites. A maximal strictly separated subset also need not be maximum. For many isolated pairs one cannot infer \(F_X(s)\asymp ms\) without a separation hypothesis: put \(m\) identical length-\(s\) segments on a triangular lattice of spacing \(3s\) in a disk of radius \(O(s\sqrt m)\). They remain separate threshold components but their total mean shadow is at most \(O(s\sqrt m)\), by the disk containing them.

A clean finite packing estimate uses [Oler's inequality](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/745BF5B96E3285103D53BCCE5D5B08AD/S000843950005428Xa.pdf): for \(s\)-separated sites in their hull \(H\), \(n\le 2|H|/(\sqrt3 s^2)+h(H)/s+1\). With planar isoperimetry this gives \(n\le 2b^2/(\pi\sqrt3)+b+1\), where \(b=h(H)/s\); degenerate hulls also satisfy this (directly for a segment). Thus \(b\ge\sqrt{\pi\sqrt3/2}\sqrt n-O(1)\). When the minimum-distance graph is connected, \(\kappa=b\).

## Fixed motifs on lattice disks: unconditional exclusion

**Proved.** Let \(\Lambda\) be a fixed triangular lattice of unit spacing, and take as centers \(\Lambda\cap B_R\), where \(M_R\) is their count. In each cell place the same fixed \(k\)-point motif of minimum distance \(1\), rescaled by \(\epsilon_R\), with one endpoint of a unit motif pair at the cell's lattice point. Assume the rescalings are bounded and every intercell distance is at least \(\epsilon_R\). Then
\[
\liminf_{R\to\infty}\frac{\kappa(X_R)}{\sqrt{kM_R}}\ge\sqrt{\pi\sqrt3/2}.
\]
In fact along any subsequence with \(\epsilon_R\to0\) the quotient diverges. No exact two-threshold model is needed. The macro lattice spacing is not an intercell threshold: for an aligned pair in neighboring cells a cross-cell distance can be \(1-\epsilon_R\). Projected intervals of a deterministic lattice are not independent events.

For a subsequence with \(\epsilon_R\ge a>0\), keep the common repeated segment of length \(a\). Fix a line direction \(v\) with dense linear flow on \(\mathbb R^2/\Lambda\), nonparallel to the segment. Only a null set of directions was excluded. The set of starting phases whose forward orbit hits the segment interior within time \(1\) contains the open parallelogram obtained by subtracting \(tv\), \(0<t<1\), from that interior, and projecting modulo \(\Lambda\). Every starting phase eventually visits this open set by density of the forward flow. Its inverse translates by nonnegative times form an open cover of the compact torus, so a finite upper bound \(T(v)\) suffices for all phases to hit within \(T(v)\). Consequently every chord of length at least \(T(v)\) through the disk of radius \(R-a\) hits a repeated segment with base inside \(B_R\). For any fixed \(0<\xi<1\), all offsets \(|t|\le (1-\xi)R\) have that chord length for sufficiently large \(R\) for each eligible \(v\). Up to null offsets these hits separate the selected pair. Integrating normalized projection lengths by dominated convergence (bounded by \(2+O(1/R)\)), then taking \(\xi\downarrow0\), gives \(F_X(\epsilon_R)=(1-o(1))\pi R=(1-o(1))h(H)\). Therefore \(\kappa\ge F_X(\epsilon_R)/\epsilon_R\), to which the finite packing bound applies using all \(kM_R\) sites. This proves the claimed constant on that subsequence.

When \(\epsilon_R\to0\), use one full segment of length \(\epsilon_R\) per center. Its crossing mass is \(\epsilon_R\); the overlap bound and inverse-distance packing from round 3 give the second moment at most \(M_R\epsilon_R+C\epsilon_R^2 M_R^{3/2}\). Cauchy–Schwarz and \(\kappa\ge F_X(\epsilon_R)/\epsilon_R\) give
\[
\frac{\kappa}{\sqrt{kM_R}}\ge
\frac{1}{\sqrt{k}\,(M_R^{-1/2}+C\epsilon_R)}\longrightarrow\infty .
\]
Every sequence relevant to the liminf has a further subsequence in one of these two regimes. This establishes the fixed-motif case, not arbitrary mosaics of motifs or the unrestricted discrete constant.

## Certificate mixing loss is settled; polynomial synthesis is not

If \((w^*,z^*)\) is optimal and balanced, then \((w_{\rm ref},0)\) is feasible and balanced. The convex combination
\[
((1-\alpha)w^*+\alpha w_{\rm ref},\ (1-\alpha)z^*)
\]
is feasible and balanced by convexity, and its objective is exactly \((1-\alpha)L^*\). Thus the loss is \(\alpha L^*\), without a bound on any entropy gradient. With a binary-encoded explicit DAG of length \(L\), the incoming weights and all costs at a bounded rational trial placement are bounded by \(2^{\mathrm{poly}(L)}\): over at most \(L\) graph layers, each layer increases total propagated weight by at most \(O(L)2^L\); entropy per unit weight is at most \(\log_2\sum_j m_j\) and each geometry term is bounded by the trial-placement diameter times a fixed normalization factor. Thus a dyadic \(\alpha\le\varepsilon/(4U)\) for any such upper bound \(U\ge\max(1,L^*)\) has polynomial bit length. The denominator need not be numerically polynomial in \(L\), and there is no need for it to be.

A zero force at an optimizer is not proof of empty interior of the feasible set. Remove structurally zero coordinates and work in the joint affine hull of the flow equations and exact linear balance. At a positive relative-interior reference flow, zero forces sit inside the respective positive-radius force bodies. The weak-oracle account is still a plan, not an exact polynomial-time algorithm: hull combinatorics can be exact on rational inputs, but Euclidean perimeters and supporting vectors generally involve irrational numbers, and membership requires guarded rational accuracy. A complete proof also needs the outer cutting-plane precision analysis and a constructive, certified rational arc decomposition, not just real support maximization or a projection onto the balance subspace.
