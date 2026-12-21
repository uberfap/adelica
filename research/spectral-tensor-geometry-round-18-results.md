# Spectral Tensor Geometry round 18: a radius-independent interior estimate

[Archived Gemini reply](gemini-round-18-reply.md) · [Round 17 qualitative transfer](spectral-tensor-geometry-round-17-results.md) · [Next bundled prompt](gemini-round-19-prompt.md)

## Audit and corrections

The bound \(O(u/\tau^2)\) for limiting mass at the short-pair cutoff is valid, and the out-of-level-set mass is in fact \(O(u)\) by the square of the \(L^2\) error. Balancing the continuum cap-defect terms with \(\tau\asymp u^{1/3}\) improves the choice \(\tau=u^{1/4}\) used in round 17. This is a continuum modulus, not a finite-size rate. For the endpoint discussion, use the sharper \(\|e\|_{\ell^p}\le\sum e\), as in round 16, rather than only the uniform upper bound \(C_0^{1-1/p}(\sum e)^{1/p}\); this still leaves \(K^{1-2/p}\) at fixed \(p>2\), so it does not by itself close the endpoint. The factor \(1/\omega(n)\) only fails to offset powers of \(d\) when it tends to zero sufficiently slowly; not every choice of \(\omega\) creates a divergence.

Neither alleged geometric gap is present in the qualitative transfer. The density-one representative was used in rounds 6 and 11 to convert essential projection to raw projection without changing area. In round 17, the cap argument takes area inequalities on each fixed physical ball after scaling and then differentiates; the limiting set \(E\) never needs to have a regular boundary, and its own outer neighborhood is never used. Witness endpoints were used only to locate compact pieces, not adjoined to them. The real obstacle to a finite-size rate is the non-effective passage through subsequence extraction and the marked-incidence weak limits, not disk stability or endpoint closure.

### An explicit microscopic-pair perturbation

The claim about cost of inserted near-duplicates needs an estimate, since they may also change shortest cross distances away from their own cut lines. Let \(X\) be 1-separated and add \(k\) satellites, each at distance \(\epsilon<1/4\) from a distinct old site. On lines splitting at least one satellite from its own anchor, total line mass is at most \(k\epsilon\) and every new intersite distance is at least \(\epsilon\), so this part contributes at most \(k\). On other lines every separated pair in the enlarged placement has anchors on opposite sides and has distance at least \(d_X(L)-2\epsilon\). Nontrivial such cuts project to nontrivial old cuts. Thus
\[
\kappa(X\cup\{\text{satellites}\})\le k+(1-2\epsilon)^{-1}\kappa(X).
\]
Taking \(k=o(\sqrt{|X|})\) and \(\epsilon\to0\) in a near-optimal lattice disk keeps the asymptotic optimum but makes the global minimum spacing arbitrarily small. A far outlier is another obstruction to controlling the *full* hull: for \(z\) the extra cost is at most \(h(X\cup\{z\})/\operatorname{dist}(z,X)\), bounded as \(|z|\to\infty\) for the fixed base configuration. Neither example disproves a quantitative estimate **after** discarding exceptional sites and appropriately rescaling.

## Interior uniform estimate for a completed mesh

**Proved.** Let \(H_K=K H_1\) be the regular hexagonal unit-triangular-lattice patch and let \(u:H_K\to\mathbb R^2\) be continuous, affine on its elementary triangles and orientation preserving on every triangle. Suppose image edges have lengths \(1\le\ell_e\le1+\epsilon_0\) with fixed small \(\epsilon_0\), and set \(E=\sum_e(\ell_e-1)\) over mesh edges. Then for a proper rotation \(Q\),
\[
\sup_{z\in H_K/2}|u(z)-u(0)-Qz|\le C E
\]
with \(C\) independent of \(K\). The theorem assumes the relevant mesh is already defined.

Identify \(\mathbb R^2\) with \(\mathbb C\). On an elementary triangle, the Gram matrix argument bounds \(\operatorname{dist}(Du,SO(2))\) by a constant times the sum of its edge strains. Edges occur in at most two triangles, each of fixed area. Consequently \(\|\operatorname{dist}(Du,SO(2))\|_2\le CE\). The classical scale-invariant \(L^2\) [geometric rigidity theorem](https://onlinelibrary.wiley.com/doi/10.1002/cpa.10048) supplies \(Q\) with \(\|D(u-Qz)\|_{L^2(H_K)}\le CE\). Let \(b=\bar\partial u\) extended by zero off \(H_K\). A rotation has zero \(\bar\partial\), and pointwise on the triangles \(|b|\le C\operatorname{dist}(Du,SO(2))\). The same fixed-area triangle estimate gives \(\|b\|_1+\|b\|_\infty+\|b\|_2\le CE\).

Let \(Tb(z)=\pi^{-1}\int b(w)/(z-w)\,dA(w)\). Splitting at \(|z-w|=1\) gives \(\|Tb\|_\infty\le C(\|b\|_1+\|b\|_\infty)\le CE\). Also \(\bar\partial Tb=b\), and \(\partial Tb\) is the degree-zero Fourier multiplier obtained by taking the ratio of the \(\partial\) and \(\bar\partial\) symbols, whose modulus is one off the origin. Hence \(\|D(Tb)\|_2\le C\|b\|_2\le CE\) by Plancherel (distributional derivatives suffice). The function \(v=u-Qz-Tb\) is holomorphic on the interior of the hexagon and \(\|Dv\|_2\le CE\). Every point of \(H_K/2\) has an interior disk of radius comparable to \(K\). Apply the mean-value inequality to \(|v'|^2\) on such disks to get \(|v'|\le CE/K\) on \(H_K/2\). Integrate along the radial segment from zero to \(z\) in that smaller convex hexagon, then add \(Tb(z)-Tb(0)\). This yields the stated estimate. ∎

For a good root with total local Voronoi excess \(o(1)\), this supplies \(o(1)\) error at half-radius **if** the whole mesh is completed with the edge strains charged once. It does not by itself bootstrap the layer induction: the next layer is attached at the uncontrolled boundary of the current mesh. Thus the endpoint remains open in this proof. Overlapping interior charts or a direct combinatorial development with no wraparound are concrete next routes.
