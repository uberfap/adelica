# Gemini round 20 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-20-results.md).

1. Independent Audit of the Non-Circular Doubling Proof — Valid (with one explicit minor condition on the buffer)
The doubling argument genuinely removes the circularity from the previous round. Here is the line-by-line audit of the three load-bearing steps:
A. Elementary frame commutation for signed basis directions (Pass)
At any \varepsilon_0-good vertex y, the six (1+\varepsilon_0)-neighbors are ordered cyclically around y, with all edge lengths in [1, 1+\varepsilon_0] and all consecutive angles in [\pi/3 - C\varepsilon_0, \pi/3 + C\varepsilon_0].
 * Define the transport map across an edge (y, y') pointing in lattice direction e \in \{\pm e_1, \pm e_2, \pm(e_2 - e_1)\} by sending the cyclic index of y' \to y to -e.
 * For an elementary triangle (y_1, y_2, y_3) with lattice steps e_1, e_2 - e_1, and -e_2, walking y_1 \to y_2 \to y_3 \to y_1 advances the cyclic neighbor index by +2 \pmod 6 at each corner (since each interior angle is \pi/3 + O(\varepsilon_0), strictly less than \pi/2, so no two sides can skip an index or collapse).
 * Three shifts of +2 \pmod 6 sum to +6 \equiv 0 \pmod 6. Thus the frame transport commutes around every elementary triangle, and because the unit triangular lattice ball \Lambda_R is simply connected, the developing map \phi : \Lambda_R \to X_n is globally well-defined as a graph homomorphism on the entire buffered ball \Lambda_R.
 * Because every triangle has side lengths in [1, 1+\varepsilon_0] and positive cyclic orientation at every corner, the piecewise-affine extension u : H_R \to \mathbb{R}^2 is an orientation-preserving immersion (\det Du\vert{}_T > 0 on every triangle T).
B. Multiplicity and pulled-back strain on a radius-4m patch (Pass)
Suppose \phi is injective on every radius-m subpatch \Lambda_m(\lambda) inside the buffered region. Cover \Lambda_{4m}(\lambda_0) by a fixed finite number M_0 = O(1) (e.g., M_0 \le 40) of radius-m subpatches \Lambda_m(\lambda_j).
 * Every lattice vertex \zeta \in \Lambda_{4m}(\lambda_0) belongs to at most M_0 subpatches \Lambda_m(\lambda_j).
 * On each individual subpatch \Lambda_m(\lambda_j), injectivity guarantees that distinct lattice vertices map to distinct sites in X_n, so each site y \in X_n is pulled back at most once per subpatch, and therefore at most M_0 times across the entire radius-4m patch.
 * Consequently, the pulled-back total excess satisfies
   
   
   where \tau_n = (K^2 d)^{1/2} = o(1). Notice that global injectivity of \phi on \Lambda_{4m} is not used here—only injectivity on each radius-m subpatch.
C. Interior O(E) estimate \implies injectivity on \Lambda_{2m} (Pass)
Does the interior O(E) estimate need global injectivity of u on H_{4m}? No:
 * The Cauchy transform w(z) = -\frac{1}{\pi}\int_{H_{4m}} \frac{\bar\partial u(\zeta)}{\zeta - z}\,dA(\zeta) is integrated over the domain H_{4m} (not the image), so it uses only the pointwise bound \vert{}\bar\partial u\vert{}_T\vert{} \le C\varepsilon_T and satisfies \Vert{}w\Vert{}_{L^\infty(\mathbb{C})} \le C E_{\mathrm{pull}} \le C M_0 \tau_n.
 * The L^2 Friesecke–James–Müller (FJM) rigidity theorem applies to any W^{1,2}(H_{4m}; \mathbb{R}^2) map (it does not require u to be injective, only \operatorname{dist}(Du, SO(2)) \le C\varepsilon_T a.e., which follows from positive orientation \det Du\vert{}_T > 0 and side lengths in [1, 1+\varepsilon_0]).
 * The Beurling–Ahlfors isometry \partial w = S(\bar\partial u) and interior Cauchy–Schwarz mean-value bound on H_{2m} \subset H_{4m} are purely domain-side analytic estimates.
 * Thus there exists (Q, b) \in SO(2) \times \mathbb{R}^2 such that
   
 * As soon as C_1 M_0 \tau_n < 1/4, any distinct \zeta_1, \zeta_2 \in \Lambda_{2m}(\lambda_0) satisfy
   
   
   forcing injectivity on \Lambda_{2m}(\lambda_0).
D. Domain buffer through all doublings (Exact requirement)
At doubling step m_j = 2^j \to 2^{j+1}, proving injectivity on all \Lambda_{2m_j}(\lambda) inside a region \Lambda_{R_{j+1}} requires that \phi be injective on all \Lambda_{m_j}(\lambda') inside \Lambda_{R_j} with R_j \ge R_{j+1} + 2m_j (so that the radius-4m_j cover stays inside \Lambda_{R_j}). Summing the geometric buffer losses:


So starting with a single buffered good ball B_{6K}(x) whose total excess is \le \tau_n = (K^2 d)^{1/2} = o(1) (which still holds for all but o(n) centers x by Markov's inequality whenever K = o(d^{-1/2})) sustains every doubling step cleanly with a single fixed constant C_1 M_0.
Verdict: The doubling proof is rigorous and complete. It closes the endpoint K = o(d^{-1/2}) with free-rotation positional error O((K^2 d)^{1/2}) = o(1) on almost all centers.
2. What Fails at K \asymp d^{-1/2} Beyond Simple Vacancies
Simple vacancies on a square sublattice of spacing \asymp d^{-1/2} already obstruct complete triangular patches at K \asymp d^{-1/2}. A second, vacancy-free obstruction at the exact same scale K \asymp d^{-1/2} comes from localized disclination dipoles / grain-boundary loops:
 * Take the unit triangular lattice and replace small disks of radius r = O(1) centered on a square grid of spacing L \asymp d^{-1/2} with slightly rotated triangular-lattice patches (angle mismatch \theta_0 = \Theta(1)).
 * Every site remains 1-separated, and there are no isolated missing sites in the interior; the Voronoi excess e(y) = \Theta(1) is concentrated on the O(1) boundary sites of each rotated inclusion.
 * The total excess is O((n/L^2)) = O(dn), so the mean deficit is d \asymp L^{-2}.
 * Yet every site lies within distance O(L) = O(d^{-1/2}) of a rotated grain boundary, so no patch of radius K \gg d^{-1/2} can remain orientation- or position-compatible with a single triangular lattice.
3. Quantitative Finite-n Substitute for the Marked-Incidence Weak Limit
For a sequence of near-minimizers X_n of \kappa, the non-quantitative step in the weak-limit argument \nu_R \Rightarrow \nu is replacing finite sums of line-hit indicators by a continuous spatial integral.
Concrete finite-n substitute (smoothing at a mesoscopic scale r):
Instead of taking a weak limit n \to \infty first, fix a mesoscopic smoothing scale r \in (1, \sqrt{n}) and define the smoothed anchor density


By Cauchy–Schwarz on the finite-n line-hit count N_t(L) = \sum_{x \in A_t} \mathbf{1}_{\{L \cap e_x \ne \emptyset\}} (where A_t = \{x \in X_n : \operatorname{nn}(x) \le t\}), you can bound F_n(t) = \mu(\{N_t \ge 1\}) directly at finite n via the Paley–Zygmund / second-moment inequality:


Splitting the off-diagonal inverse-distance sum \sum_{x, y \in A_t} \Vert{}x - y\Vert{}^{-1} at the mesoscopic scale r separates:
 * the near pairs (\Vert{}x - y\Vert{} \le r), which are bounded deterministically by O(t^2 r \vert{}A_t\vert{}) via 1-separation / bounded occupancy, and
 * the far pairs (\Vert{}x - y\Vert{} > r), which agree with the continuous Coulomb energy \iint_{\Vert{}z-z'\Vert{} > r} q_{t,r}(z) q_{t,r}(z') \Vert{}z - z'\Vert{}^{-1}\,dz\,dz' up to an explicit O(t/r) relative error.
This eliminates the subsequential weak limit \nu_R \Rightarrow \nu entirely for the L^2 second moment, replacing it with an explicit finite-n error term O(t^2 r / \vert{}A_t\vert{}^{1/2} + t/r) that can be optimized directly in r.

