# Spectral Tensor Geometry round 7: remove per-motif packing assumptions

[Archived Gemini reply](gemini-round-7-reply.md) · [Round 6 subset-shadow proof](spectral-tensor-geometry-round-6-results.md) · [Round 8 prompt](gemini-round-8-prompt.md)

## Audit and repair of the coloring example

As written, \(\sqrt3\Lambda\) is not a sublattice in the same orientation. For \(\Lambda=\mathbb Z+\mathbb Z\omega\), \(\omega=e^{i\pi/3}\), use \(\Lambda'=(1+\omega)\Lambda\), an index-three rotated sublattice. Its Voronoi hexagon \(H\) has inradius \(\sqrt3/2\), circumradius one, and vertices the six nearest unit-lattice sites. The other two cosets lie at honeycomb vertices. The reply does not check the distances involving type 2, and the proposed “spread or cluster” dichotomy is not a theorem.

The counterexample to **forcing close intercell pairs** can nevertheless be repaired. Take \(s=1/N\) with even \(N\) large, and \(K_1\) a slightly rotated spacing-\(s\) triangular patch in \((1-2s)H\), of size \(k_1s^2=3+O(s)>1\). If desired use only the threshold component containing zero: every within-distance-\(s\) lattice path leading inward from the bulk through successive nearest lattice cells can be replaced more simply by taking a connected nearest-neighbor patch filling the polygon except for an \(O(s)\) boundary band. Here is a precise construction of such a patch. Tile by closed regular elementary triangular faces of the rotated lattice. Take the vertices of all faces meeting the concentric polygon \((1-5s)H\). These faces have diameter \(s\) and are contained in \((1-2s)H\), since the normal boundary margin is \(3s\sqrt3/2>s\). Their intersection graph is connected: the faces cover the connected inner polygon, and every face meets it; alternatively follow a straight path in the inner polygon through a chain of faces that share vertices. Distinct lattice faces that meet share a vertex or edge. The resulting vertex graph is \(s\)-connected and has the claimed count by lattice area and a boundary band of width \(O(s)\). It contains the rotated points \(\pm 1/2\). Put a centered pair of length \(1.2s\) on each other coset. A honeycomb vertex is at distance at least \(\sqrt3 s\) from every shrunken type-1 hexagon: it is outside or on each original hexagon, which was moved inward by that normal margin. Thus even the type-2 points are at distance at least \((\sqrt3-0.6)s>s\) from type 1. Type-2 centers are unit-separated, so different such pairs have distances at least \(1-1.2s>s\); distinct type-1 hulls have separating parallel support lines at least \(2\sqrt3s\) apart (use a nearest-hexagon tiling boundary, or the inward strip margin in both hexagons). In particular all realized distances are at least \(s\). Yet hypothetically placing type 1 at adjacent centers \(0,1\) would yield the positive distance \(|e^{i\varphi}-1|<s\) between two rotated points \(\pm e^{i\varphi}/2\) if the rotation \(\varphi\ne 0\) is small. This refutes the proposed implication about short intercell pairs, not the sharp bound.

## Theorem: arbitrary mixtures of a finite menu of fixed motifs

Let \(\Lambda\) be a fixed full-rank planar lattice, \(Y_R=\Lambda\cap B_R\), and choose, independently at every \(y\in Y_R\), any element of a **finite fixed list** of bounded finite motifs, each with at least two distinct sites. Let \(X_R\) be their translated sites, assumed distinct across all cells. Then
\[
\liminf_{R\to\infty}\frac{\kappa(X_R)}{\sqrt{|X_R|}}\ \ge\ \sqrt{\frac{\pi\sqrt3}{2}}.
\]
No hypotheses on internal connectivity thresholds, equal cardinalities, hull overlap, or per-motif packing are needed. The unrestricted planar conjecture is not covered.

**Proof.** Fix a finite threshold \(B\) at least as large as one chosen internal pair length in each motif. Pairs of length at most \(B\) belong to finitely many templates: a cell displacement in a bounded part of \(\Lambda\), two motif labels and two site indices. Orient each unordered template once, so each realized edge has a unique anchor cell. For each template \(\tau\), write \(d_\tau>0\) for the segment length; impossible zero-length coincidences are excluded by distinctness. On the spatial scale \(x=y/R\), pass along a subsequence realizing the liminf to weak limits of \(R^{-2}\) times the anchor-cell counting measures for each template and of \(R^{-2}\) times the site counting measure. Write \(\rho_\tau(x)\) for the template densities and \(\rho(x)\) for the site density. These are bounded by constants from the lattice Riemann sum and the finite motif list. The bounded site offsets vanish on rescaling. All densities vanish outside \(B_1\), and \(|X_R|/R^2\to\int\rho>0\).

For \(0<t\le B\) put \(q_t=\sum_{d_\tau\le t}\rho_\tau\) and \(E_t=\{q_t>0\}\). For every ball \(D\) in normalized coordinates, retain sites of \(X_R\) inside \(RD\), then delete at most one endpoint per pair of length at most \(t\) inside that ball until none remain. Every such pair is counted among templates anchored within a fixed-distance enlargement of \(RD\), independently of \(R\). The remainder is \(t\)-separated, so Oler's bound in a disk gives
\[
\int_D\rho-\int_D q_t\ \le\ \frac{2}{\sqrt3 t^2}|D| .
\]
Indeed the boundary term is \(O(R)\) for fixed \(D,t\), and dividing by \(R^2\) and passing to the weak limits gives this inequality, since ball boundaries have zero area. Differentiating gives \(\rho-q_t\le 2/(\sqrt3 t^2)\) a.e. Use all rational \(t\in(0,B)\) on a common full-measure set. At each position \(x\) let \(a(x)=\min\{d_\tau:\rho_\tau(x)>0\}\), with \(\min\emptyset=\infty\). For \(t<a(x)\), \(q_t(x)=0\), so letting \(t\uparrow a(x)\) yields \(\rho(x)\le 2/(\sqrt3 a(x)^2)\). The chosen internal pairs ensure \(a(x)\le B\) almost everywhere in the unit disk; outside it \(\rho=0\).

For each template, the line-hit count converges strongly in \(L^2\) by the round 6 proof applied to its subset of anchor cells and its fixed segment; a fixed segment offset only adds a translation tending to zero in normalized coordinates. The limit is the line integral of \(\rho_\tau\) times the segment's projected length. For fixed \(t\le B\), the finitely many limits add strongly, and away from finitely many directions their sum is positive exactly when the slice integral of \(q_t\) is positive. Positivity gives a lower bound for the limiting measure of lines hitting at least one pair of length at most \(t\). The density-point/Fubini step of round 6 and the mean-shadow theorem then yield
\[
\liminf F_{X_R}(t)/R\ \ge\ M(E_t)\ \ge\sqrt{\pi|E_t|}.
\]
Here one can replace \(E_t\) by its density-one points for the shadow step; this preserves area. At \(t\ge B\), use monotonicity and \(E_B=B_1\) up to null sets. In all integrals let \(E_t=\{a\le t\}\) (equivalent a.e.). Fatou and the integral triangle inequality in \(L^2(dx)\) give
\[
\liminf\frac{\kappa(X_R)}R
\ge
\sqrt\pi\int_0^\infty \frac{\|\mathbf1_{\{a\le t\}}\|_2}{t^2}\,dt
\ge
\sqrt\pi\|1/a\|_2
\ge
\sqrt{\pi\sqrt3/2}\left(\int\rho\right)^{1/2}.
\]
The last step is the local packing inequality. Divide by the limit of \(\sqrt{|X_R|}/R\). ∎

The argument couples packing and short-pair visibility through *local densities*, rather than forcing intercell pairs at a single scale. Extending the hit-count proof to variable segment marks is a next step; configurations without microscopic separation/occupancy control are not addressed here.
