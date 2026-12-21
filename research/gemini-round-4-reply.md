# Gemini round 4 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-4-results.md) for what holds up.

Scope note: As requested, no repository or code execution is used here. All proofs and audits below are self-contained.
1. The projection-average inequality M(E) \ge \sqrt{\pi \vert{}E\vert{}}
1.1. Connected sets (including all tangent and overlapping unions) — PROVED
For every connected bounded measurable set E \subset \mathbb{R}^2—in particular, every single convex body and every connected finite union of convex bodies or disks (tangent or overlapping)—we have


with equality if and only if E agrees with a disk up to a set of measure zero.
Proof. Because orthogonal projection \operatorname{proj}_\theta : \mathbb{R}^2 \to \mathbb{R} is continuous and linear, \operatorname{proj}_\theta(E) is a connected subset of \mathbb{R} (an interval) whose endpoints match those of \operatorname{proj}_\theta(\operatorname{conv}(E)). Hence


for every \theta \in [0, \pi). By Cauchy’s perimeter formula and the classical planar isoperimetric inequality,

1.2. Comparison of separated, tangent, and overlapping disks — PROVED for k = 2
For any two disks E = B(c_1, r_1) \cup B(c_2, r_2) at center distance d = \Vert{}c_1 - c_2\Vert{}:
 * Overlapping or tangent (d \le r_1 + r_2): E is connected, so Section 1.1 gives M(E) \ge \sqrt{\pi \vert{}E\vert{}} directly.
   * Check on two tangent unit disks (r_1 = r_2 = 1, d = 2): \vert{}\operatorname{proj}_\theta E\vert{} = 2 + 2\vert{}\cos\theta\vert{}, giving M(E) = \pi + 2 \approx 5.1416 > \pi\sqrt{2} \approx 4.4429.
   * Check on two overlapping unit disks (0 < d \ll 1): M(d) = \pi + d, while \vert{}E(d)\vert{} = \pi + 2d - \frac{d^3}{12} + O(d^5) gives \sqrt{\pi\vert{}E(d)\vert{}} = \pi + d - \frac{d^2}{2\pi} + O(d^3). The first-order terms match, and M(d) wins by +\frac{d^2}{2\pi}.
 * Separated (d > r_1 + r_2): For every \theta \in [0, \pi),
   
   
   which is pointwise non-decreasing in d while \vert{}E\vert{} = \pi(r_1^2 + r_2^2) is constant. Hence M(E) is strictly minimized at tangency d = r_1 + r_2, where it already exceeds \sqrt{\pi \vert{}E\vert{}}.
1.3. General disconnected unions of k \ge 3 convex bodies — OPEN
 * Far-separated regime: If the components K_1, \dots, K_k are scaled apart so their pairwise distances grow to \infty, almost every direction separates their projections completely, giving
   
 * Arbitrary k \ge 3 disjoint disks or convex bodies: Neither a proof nor a counterexample is established here. The monotonicity argument for k = 2 fails for k \ge 3 because translating one component closer to another can cause its projection to pass through a third component, making \vert{}\operatorname{proj}_\theta E\vert{} non-monotone in pairwise distances.
1.4. What this would and would not imply for the discrete \kappa(X) problem
 * What it would imply: If M(E) \ge \sqrt{\pi\vert{}E\vert{}} holds universally (and the discrete-to-continuum superlevel link is made rigorous), then integrating over superlevel sets E_s = \{\rho > s\} gives the continuum optimizer: a uniform disk of radius \sqrt{\frac{\sqrt{3}}{2\pi}}\sqrt{n}, reproducing \sqrt{\pi\sqrt{3}/2}\sqrt{n}.
 * What it would NOT imply: It does not settle the discrete sharp constant \lim_{n\to\infty}\kappa_n^{\min}/\sqrt{n} = \sqrt{\pi\sqrt{3}/2}. A bounded value of \sum_j \sqrt{m_j} only forces the MST edge count into a bounded tail of the largest K dyadic scales—it does not prevent O(1) distinct scales from each holding \Theta(n) edges, so one cannot reduce the discrete problem to a single dominant scale where Thue’s circle-packing bound applies directly.
2. Audit of the polynomial certificate-size argument
Most steps in the proposed argument survive the bit-length audit, with one fatal trap if logarithm verification uses naive integer powers and one explicit requirement on the balance-correction step.
Step-by-step audit
 * Mixing with a rational uniform reference flow w_{\mathrm{ref}} — VALID (\mathrm{poly} bit length).
   Let w_\alpha = (1 - \alpha)w^* + \alpha w_{\mathrm{ref}} with \alpha = \varepsilon / \mathrm{poly}(\mathrm{input}). Because w_{\mathrm{ref}} gives every structurally positive coefficient a 2^{-\mathrm{poly}(\mathrm{input})} floor and c_P is concave,
   
 * Shrinking the force tuple by (1 - \delta) and approximating short assignments — VALID (\mathrm{poly} bit length).
   Choosing \delta = \varepsilon / \mathrm{poly}(\mathrm{input}) yields relative-interior slack \ge \delta c_P(w_\alpha)/\sqrt{\vert{}P\vert{}}, whose reciprocal still has bit length O(\mathrm{poly}(\mathrm{input}) + \log(1/\varepsilon)). Approximating each of the at most 2\vert{}P\vert{}-1 short real extreme assignments (each with \le \vert{}P\vert{} arcs) via stereographic rationals u(t) = \bigl(\frac{1-t^2}{1+t^2}, \frac{2t}{1+t^2}\bigr) requires endpoint error \eta = \Theta(\delta / \vert{}P\vert{}^2), hence bit length O(\log(1/\eta)) = O(\mathrm{poly}(\mathrm{input}) + \log(1/\varepsilon)).
 * Rounding inside \ker(B) + hemisphere-pair diamond correction — VALID (\mathrm{poly} bit length).
   Because B is a \{0, \pm 1\} incidence matrix with O(n) rows, solving B \Delta z = -r for the rounding residual r has subdeterminants bounded by Hadamard’s bound n^{n/2}, so the correction \Delta z has polynomial bit length O(n\log n + \log(1/\Vert{}r\Vert{})). On each active support P, hemisphere pair forces (\pm e_k, \mp e_k) on a spanning tree of \vert{}P\vert{}-1 edges span Z_P with inverse entries bounded by \vert{}P\vert{}, so expressing \Delta z_P as a rational combination of diamond vertices preserves polynomial bit length.
 * Hidden exponential blowup trap — Logarithm lower-bound certification.
   To preserve c_P(w_\alpha) \ge \underline{c}_P with additive loss \le \varepsilon/4, the rational lower bounds on \log_2(a/b) must be accurate to \eta_{\log} = \varepsilon / \mathrm{poly}(\mathrm{input}).
   * If certified via naive integer power inequalities a^r \ge b^r 2^p, then r = \Theta(1/\eta_{\log}), which is exponential in \log(1/\varepsilon) and in the input encoding length.
   * To preserve true polynomial bit length in \operatorname{poly}(\mathrm{input}, \log(1/\varepsilon)), the verifier must accept a rapidly converging rational certificate for \log_2(a/b) (e.g., \operatorname{artanh} / Padé series with explicit tail bound).
Existence vs. efficient synthesis vs. present verifier support
 * Bit-size existence: Conditional on fast-converging log certificates—polynomial in (\mathrm{input}, \log(1/\varepsilon)) with rational Carathéodory mixtures and hemisphere-pair corrections.
 * Efficient synthesis: Also achievable in time polynomial in (\mathrm{input}, \log(1/\varepsilon)) via convex optimization (since the separation oracle for K_P is just planar convex-hull half-perimeter evaluation in O(\vert{}P\vert{}\log\vert{}P\vert{}) time), once the optimal active set is identified.
 * Present adelica verifier support: Does not yet support this full schema (general recursive DAG flows, Carathéodory mixtures of rational arc assignments, hemisphere-pair corrections, and series-based log certificates).

