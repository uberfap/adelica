# Spectral Tensor Geometry round 8: marked segments and bounded-occupancy placements

[Archived Gemini reply](gemini-round-8-reply.md) · [Round 7 local packing argument](spectral-tensor-geometry-round-7-results.md) · [Round 9 prompt](gemini-round-9-prompt.md)

## Audit: marked-segment convergence is valid

For endpoints \([y,y+v_y]\), define the normalized incidence by counting hits of the rescaled segments \([y/R,(y+v_y)/R]\) and dividing by \(R\). It is cleaner to use the joint measure \(R^{-2}\sum_y\delta_{(y/R,v_y)}\) rather than the probability normalization. If the limit disintegrates as \(g(x)\,dx\,d\nu_x(v)\), the limiting incidence is
\[
J(\theta,t)=\int_{L_{\theta,t}}g(x)\int |v\cdot u_\theta|\,d\nu_x(v)\,d\mathcal H^1(x).
\]
In Gemini's lattice setup \(g=1/c(\Lambda)\) on the unit disk. The limiting second-moment kernel is \(|v\cdot u|\,|w\cdot u|/(2|x-z|)\), with \(u\) a normal to \(z-x\). The factor \(1/2\) comes from line measure. In the overlap derivation interpret \([0,a]\) as the interval with unordered endpoints, and unwrap the angle modulo \(\pi\) (flipping offsets as needed). For \(D\ge4b\), scaling the shift by \(D\) gives the product of interval lengths by Fubini, with error \(O_b(D^{-2})\); absorb \(D<4b\) into the short-distance terms. A continuous cutoff can be used rather than a hard discontinuity at the truncated diagonal. No lower bound on mark length is needed for strong convergence. To infer visibility from positive mark density one must discard zero marks; for nonzero marks the exceptional perpendicular directions have product measure zero by Fubini, not necessarily a uniform positive lower bound.

Nothing in the strong-\(L^2\) proof requires a lattice if the number of segment bases in each physical unit disk is bounded (counting multiplicity). For \(O(R^2)\) bounded marks in a physical disk \(B_{CR}\), the spatial marginal of any weak limit is bounded by an absolute multiple of the occupancy bound, by covering balls with unit disks and differentiating. Weak convergence of \(J_R\) follows by testing projection intervals. In the norm calculation \(O(1)\)-distance pairs, including repeated bases, contribute \(O(R^{-1})\) in all. Packing into unit disks gives \(O(j)\) bases per unit annulus of radius \(j\ge1\) around each base (cover the annulus with \(O(j)\) unit disks), so the far-field overlap errors contribute \(O(\log R/R)\) in all. The truncated singular main term from \(0<|x-z|<d\), outside the physical short-distance range, is \(O(d+R^{-1})\), and the continuum term is \(O(d)\) by bounded spatial density. Off the diagonal the kernel is continuous, independently of irregular dependence of the marks on position. The line-pair Jacobian from round 6 identifies the limiting norm. These observations prove strong \(L^2\) convergence in this bounded-occupancy setting, allowing finitely many marks per base.

## Sharp lower bound for bounded-occupancy configurations of diameter O(sqrt(n))

**Theorem.** For a sequence of distinct \(n\)-site planar sets \(X_n\), suppose, after similarities, \(X_n\subset B_{C\sqrt n}\) and every unit disk contains at most \(K\) sites, where \(C,K\) are independent of \(n\). Then
\[
\liminf_{n\to\infty}\kappa(X_n)/\sqrt n\ge\sqrt{\pi\sqrt3/2}.
\]
In particular a fixed positive minimum spacing suffices for the occupancy assumption. Neither a lattice nor a fixed list of motifs is needed.

**Separated case.** First suppose minimum spacing is at least \(a>0\). Set \(R=\sqrt n\). Along a liminf subsequence extract a weak limit \(\rho(x)\,dx\) of the scaled site measures (total mass one) and, jointly for each positive rational \(t\), a weak limit of the marked measure of all unordered pairs of length at most \(t\), anchored once at an endpoint and marked by the displacement to the other. The number of such marks per base is uniformly bounded for each fixed \(t\); their lengths lie in \([a,t]\) when there are marks. Denote the spatial density of this pair measure by \(q_t\). The densities are a.e. monotone in rational \(t\) by domination of the counting measures, simultaneously on a common full-measure set.

Delete one endpoint per short pair in a physical ball and apply [Oler's inequality](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/745BF5B96E3285103D53BCCE5D5B08AD/S000843950005428Xa.pdf) to the remaining \(t\)-separated points, as in round 7. After dividing by \(R^2\) and differentiating, this gives \(\rho-q_t\le2/(\sqrt3t^2)\) almost everywhere. If \(d(x)=\inf\{t\in\mathbb Q_{>0}:q_t(x)>0\}\) (infinity for the empty set), then \(\rho\le 2/(\sqrt3d^2)\), by taking rational \(t\uparrow d\) where \(q_t=0\).

For rational \(t\) the marked-incidence limit is positive for almost every line with positive slice integral of \(q_t\): for almost every \((x,\theta)\), a positive mass of nonzero marks integrates to a positive projected length if \(q_t(x)>0\), by Fubini; then apply Fubini on the slices. Strong convergence and the density-point argument from round 6 imply
\[
\liminf F_{X_n}(t)/R\ge M(\{q_t>0\})\ge\sqrt{\pi|\{q_t>0\}|}.
\]
Only the last inequality with density-one representatives is needed. For any real \(s>0\), monotonicity and a cofinal rational sequence \(t\uparrow s\) give the lower bound \(\sqrt{\pi|\{d<s\}|}\) for the corresponding liminf, regardless of ties. Fatou and the integral triangle inequality in \(L^2(dx)\) yield
\[
\liminf\kappa(X_n)/R\ge\sqrt\pi\,\|1/d\|_2
\ge\sqrt{\pi\sqrt3/2}\sqrt{\int\rho}=\sqrt{\pi\sqrt3/2}.
\]
The mean-shadow inequality used here is [Karasev–Petrunin–Plakhov](https://arxiv.org/html/2606.10608v2).

**Removing a minimum-spacing hypothesis under bounded occupancy.** For \(0<b\le1\) let \(N_b\) count sites whose nearest neighbor is at distance \(<b\). In each dyadic band \([r,2r)\) with \(r\le b\), select one nearest-neighbor segment for every anchor with nearest-neighbor distance both in the band and \(<b\); let \(m_r\) count these anchors. The count \(H_r(L)\) of crossings has first moment at least \(r m_r\). Pairs of bases at distance at most one contribute \(O_K(r m_r)\) to the second moment; there are \(O_K(1)\) such bases per anchor, and each intersection has mass at most \(2r\). For more distant bases the Crofton overlap bound \(O(r^2/D)\) and occupancy packing give reciprocal-distance sum \(O_K(\sqrt{m_r})\) per anchor, by sorting distant neighbors using the quadratic bound for counts in disks. Including diagonal terms,
\[
\int H_r^2\,d\mu\le C_K(rm_r+r^2m_r^{3/2}).
\]
Cauchy–Schwarz gives \(F(2r)\ge c_K r m_r/(1+r\sqrt{m_r})\). Integrate on disjoint dyadic intervals \([2r,4r)\) and sum:
\[
N_b\le C'_K(1+b\sqrt n)\kappa(X_n).
\]
Along a subsequence with \(\kappa(X_n)\le L\sqrt n\) this permits removing all sites with nearest neighbor \(<b\) at cost at most \(O_K(Lb)n+o(n)\) sites. The remaining set is \(b\)-separated, lies in a disk of radius \(O(\sqrt{n-N_b})\) for sufficiently small fixed \(b\), and has \(\kappa\) no larger than the original (each line's inverse shortest crossing distance can only decrease under deletion). Apply the separated case and then let \(b\downarrow0\). If the liminf was infinite, there was nothing to prove. ∎

The argument does not handle arbitrary diameter after normalization by a scale with bounded occupancy, or arbitrary unbounded microscopic occupancy. Those are genuine remaining compactness/multiscale issues, not conditions established by Gemini's marked-segment lemma.
