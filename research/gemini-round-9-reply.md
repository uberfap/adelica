# Gemini round 9 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-9-results.md).

Status: Proved. A single exact overlap-loss inequality yields asymptotic superadditivity \kappa(X_1 \cup X_2) \ge (1 - o(1))(\kappa(X_1) + \kappa(X_2)) in both the far-apart regime and the widely-separated-scales regime (even when the two configurations overlap completely).
Lemma (Exact Two-Piece Overlap Bound)
Let X_1, X_2 \subset \mathbb{R}^2 be finite, disjoint sets of distinct sites, and write


(taking s_i = \infty if \vert{}X_i\vert{} \le 1). Let \mathcal{L}_i be the set of lines separating X_i. Then:

Moreover, the overlap measure satisfies:
 * Unconditional bound (works with arbitrary overlap):
   
 * Spatial-separation bound: If X_i \subseteq B(p_i, r_i) with D := \Vert{}p_1 - p_2\Vert{}_2 > r_1 + r_2, then
   
Proof
Using the convention 1/\infty = 0, every line L avoiding X_1 \cup X_2 satisfies d_{X_1 \cup X_2}(L) \le \min(d_{X_1}(L), d_{X_2}(L)). By the elementary identity \max(a, b) = a + b - \min(a, b) for a, b \ge 0,


(Outside \mathcal{L}_1 \cap \mathcal{L}_2, at least one of 1/d_{X_1}(L) and 1/d_{X_2}(L) vanishes, so their minimum is zero.) On \mathcal{L}_1 \cap \mathcal{L}_2 we have d_{X_i}(L) \ge s_i for both i = 1, 2, hence \max(d_{X_1}(L), d_{X_2}(L)) \ge \max(s_1, s_2). Integrating with respect to d\mu(L) = \frac{1}{2}\,d\theta\,dt yields the main inequality.
For the overlap bounds:
 * By Cauchy's perimeter formula, \mu(\mathcal{L}_i) = h_i, so \mu(\mathcal{L}_1 \cap \mathcal{L}_2) \le \min(h_1, h_2).
 * If L_{\theta, t} \in \mathcal{L}_1 \cap \mathcal{L}_2 meets both B(p_1, r_1) and B(p_2, r_2), then \vert{}\langle p_1, u_\theta \rangle - t\vert{} \le r_1 and \vert{}\langle p_2, u_\theta \rangle - t\vert{} \le r_2, so by the triangle inequality
   
   
   The angle \phi \in [0, \pi/2] between u_\theta and (p_2 - p_1)^\perp therefore satisfies \frac{2}{\pi}\phi \le \sin\phi \le \frac{r_1 + r_2}{D}, so the set of admissible \theta \in [0, \pi) has Lebesgue measure at most 2 \cdot \frac{\pi(r_1 + r_2)}{2D} = \frac{\pi(r_1 + r_2)}{D}. For each fixed \theta, the admissible offsets t lie in an interval of length at most 2\min(r_1, r_2). Integrating with \frac{1}{2}\,d\theta\,dt gives
   
Immediate Corollaries (Asymptotic Additivity)
Suppose X_i (i = 1, 2) has size n_i, minimum separation s_i, and lies in a disk of radius r_i = O(s_i \sqrt{n_i}), so that h_i \le \pi r_i = O(s_i \sqrt{n_i}). Assume \kappa(X_i) \ge (\alpha - o(1))\sqrt{n_i} (for instance, \alpha = \sqrt{\pi\sqrt{3}/2} under your bounded-occupancy hypothesis).
 * Widely different scales (arbitrary overlap allowed):
   Suppose s_1 \ll s_2, i.e., s_1 / s_2 = o(1). Even if X_1 sits completely inside \operatorname{conv}(X_2), bound (1) gives
   
   
   Thus
   
 * Far-apart subconfigurations (same or comparable scales allowed):
   Without loss of generality let s_1 \le s_2. By bound (2), the overlap loss satisfies
   
   
   Hence whenever D \gg s_1 \sqrt{\max(n_1, n_2)} (for equal scales s_1 = s_2 = 1 and n_1 \asymp n_2 \asymp n, this is simply D \gg \sqrt{n}, i.e., separation larger than the disk radii by any growing factor), the loss is o\bigl(\sqrt{n_1} + \sqrt{n_2}\bigr), and again
   
Where this bound is not sharp: When two configurations lie at the same scale (s_1 = s_2 = 1) and are only constantly separated (D = \Theta(r_1 + r_2)), the loss O(r_1 r_2 / D) = O(\sqrt{n}) is of the same order as \kappa(X_1) because the two disks genuinely share \Theta(\sqrt{n}) Crofton mass of lines. In that adjacent-same-scale regime, one must instead merge X_1 \cup X_2 into a single bounded-occupancy configuration and apply the single-scale theorem directly.
