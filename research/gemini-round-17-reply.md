# Gemini round 17 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-17-results.md).

1. Improving K = o(d^{-1/3}) to K = o(d^{-1/p}) for Every Fixed p > 2 — Proved
The o(d^{-1/3}) bound is not optimal: it came only from throwing away the individual Voronoi excesses e(y) := \vert{}W(y)\vert{} - \frac{\sqrt{3}}{2} \ge 0 and replacing them with a single thresholded count \vert{}B_\varepsilon\vert{} = O(dn/\varepsilon). By feeding the L^p excesses directly into the Friesecke–James–Müller (FJM) + Morrey inequality and summing over dyadic radii, we improve the guaranteed patch radius to


(hence K = o(d^{-1/2 + \eta}) for every \eta > 0), coming arbitrarily close to the vacancy-grid ceiling O(d^{-1/2}).
Proof
 * Pointwise excess controls local edge strain.
   Fix a small absolute constant \varepsilon_0 \in (0, 0.05]. Call a vertex y \in X_n \varepsilon_0-good if it has exactly six neighbors y_1, \dots, y_6 in G_{1+\varepsilon_0}(X_n), and write \varepsilon_{y, y_j} := \Vert{}y - y_j\Vert{} - 1 \in [0, \varepsilon_0]. From the truncated Voronoi cap identity
   
   
   because \psi(\theta) is strictly decreasing on (0, \pi/6] with \psi(\pi/6) = 0 and \psi'(\pi/6) < 0, there is an absolute constant c_0 > 0 such that
   
   
   for every \varepsilon_0-good site y. Moreover, e(y) is uniformly bounded above by C_0 := \frac{\pi}{3} - \frac{\sqrt{3}}{2}, so for any fixed p > 2,
   
 * Excluding \varepsilon_0-bad vertices.
   Since \varepsilon_0 is now fixed (independent of d and K), the Voronoi cap penalty gives \vert{}B_{\varepsilon_0}\vert{} = O(D/\varepsilon_0) = O(dn). By a union bound over graph balls of radius K + 1 (size O(K^2)), the number of centers x \in X_n whose ball B_{K+1}(x) contains an \varepsilon_0-bad vertex is O(K^2 dn), which is o(n) whenever K = o(d^{-1/2}).
 * Dyadic FJM + Morrey averaging (closing the induction).
   Fix p > 2 and a small constant \delta > 0 (small enough that positional error \le \delta closes all mesh cycles and preserves injectivity and orientation in the layer-by-layer induction). For a center x with all vertices in B_{K+1}(x) \varepsilon_0-good, on each layer m = 2^j \le K the piecewise-affine mesh interpolation u : H_m(x) \to \mathbb{R}^2 satisfies
   
   
   By L^p geometric rigidity and Morrey’s inequality on H_m(x), the free-rotation positional error is bounded by \delta whenever
   
   
   Applying Markov’s inequality to each dyadic radius m = 2^j (0 \le j \le \lceil \log_2 K \rceil), and using that each site y \in X_n lies in O(m^2) balls B_m(x):
   
   
   Because \frac{1}{n}\sum_y e(y)^p \le C_0^{p-1} d and \sum_{j=0}^{\lceil \log_2 K\rceil} 2^{jp} is a geometric series dominated by its top term O(K^p), the total fraction of centers x failing this condition at any dyadic scale m \le K is at most
   
   
   On every remaining center x, the induction closes up to radius K with free-rotation positional error \le \delta (and applying the same estimate with any \delta_n \to 0 satisfying K^p d / \delta_n^p \to 0 gives o(1) positional error whenever K = o(d^{-1/p})). \square
(Obstruction check: Deleting D sites on a regular square sub-grid of spacing \asymp d^{-1/2} puts every site within distance O(d^{-1/2}) of a vacancy, so O(d^{-1/2}) is a hard upper ceiling for defect-free / o(1)-error patches. The remaining open gap is only the d^\eta factor between d^{-1/p} and d^{-1/2}.)
2. Audit: Unrestricted Near-Minimizers of \kappa — Conditional / Two Gaps Isolated
Suppose X_n \subset \mathbb{R}^2 (\vert{}X_n\vert{} = n) satisfies \kappa(X_n) \le \bigl(\sqrt{\pi\sqrt{3}/2} + o(1)\bigr)\sqrt{n}, with no initial spacing assumption.
 * What does work: Once the extracted pieces are made closed and asymptotically superadditive, strict concavity of t \mapsto \sqrt{t} (\sum_i \sqrt{c_i} > 1 for any partition into \ge 2 positive fractions) forces one dominant piece X'_n to hold (1 - o(1))n sites at a single scale r_n with \kappa(X'_n)/\sqrt{\vert{}X'_n\vert{}} \to \sqrt{\pi\sqrt{3}/2}.
 * The two exact missing steps to reach local triangular patches on almost all remaining sites:
   * Endpoint-closure / single-scale isolation (quantifier order): In the dyadic extraction, a retained anchor x in the dominant scale group r_n may have its witness endpoint y_x in a discarded tail or a different scale group. To apply the sharp compact lemma to the dominant piece alone without losing a constant factor 1/C, one must first refine to (1+\varepsilon)-adic bands and prove that inter-group / tail-anchored witnesses contribute o(n) anchors (or bound them inside the o(\sqrt{n}) overlap error).
   * The stability bridge (compact \to non-compact): Even after isolating a single-scale dominant piece with 1-separated sites and \kappa(X'_n)/\sqrt{\vert{}X'_n\vert{}} \to \sqrt{\pi\sqrt{3}/2}, getting local triangular patches via Task 1 requires proving that its packing deficit d(X'_n) \to 0. In the current compact-equality route, this requires either:
     * a quantitative stability theorem for KPP (\inf_{D\text{ disk}} \vert{}K \triangle D\vert{} \le \omega(M(K) - \sqrt{\pi})) to pass from inner compact near-extremizers K_m \subseteq E_t to \vert{}E_t \triangle D\vert{} = 0; or
     * a proof that bypasses the essential-projection gap M^{\mathrm{ess}}(E_t) \ge \sqrt{\pi\vert{}E_t\vert{}} and avoids Hausdorff limits of inner compact sets (since M is upper, not lower, semicontinuous under d_H).
3. Concrete Test for Disk Rigidity Beyond Hausdorff Compactness
A clean diagnostic separating density-one equality from closure/Hausdorff inflation is the area-defect test under interior perforation vs. boundary spikes:
 * Take the open unit disk D^\circ and attach a zero-area radial segment [1, 2] \times \{0\}: the set of density-one points is D^\circ (satisfying M(D^\circ) = \pi = \sqrt{\pi\vert{}D^\circ\vert{}}), while its Hausdorff closure \overline{E} has strictly larger shadow M(\overline{E}) = \pi + 1 > \sqrt{\pi\vert{}\overline{E}\vert{}}.
 * Conversely, take D^\circ and remove m tiny interior disks of total area \eta > 0 (whose projections are completely covered by the outer ring): \vert{}\pi_\theta(E)\vert{} = 2 for every \theta, so M(E) = \pi while \vert{}E\vert{} = \pi - \eta, giving the linear shadow deficit
   
   
   This shows that any valid stability proof ruling out interior holes in an almost-extremizer E only needs to control the linear area deficit \vert{}D \setminus E\vert{} \le 2\bigl(M(E) - \sqrt{\pi\vert{}E\vert{}}\bigr) once a containing disk D of matching shadow M(D) = M(E) is identified—the hard part is ruling out non-convex outer shapes without losing shadow under Hausdorff limits.
