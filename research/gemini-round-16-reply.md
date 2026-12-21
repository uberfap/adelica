# Gemini round 16 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-16-results.md).

1. Audit of the Linear O(K\varepsilon) Bound and the Mesh Induction
Status: Proved (for a free global rotation Q_K \in SO(2) on the ball B_K), and the order O(K\varepsilon) is sharp.
What FJM + Morrey actually gives
Suppose an embedded, orientation-preserving triangular mesh \phi : \Lambda_K \to X is already given on the graph ball \Lambda_K (in the unit triangular lattice \Lambda = \mathbb{Z} + \mathbb{Z}e^{i\pi/3}), with every edge length in [1, 1+\varepsilon]. Let u : H_K \to \mathbb{R}^2 be its piecewise-affine interpolation on the hexagonal domain H_K = \operatorname{conv}(\Lambda_K).
 * Pointwise gradient bound: On each triangle T, all side lengths lie in [1, 1+\varepsilon] and all angles lie in [\pi/3 - C_0\varepsilon, \pi/3 + C_0\varepsilon] (by the Law of Cosines). Hence the metric tensor satisfies Du\vert{}_T^\top Du\vert{}_T = I + O(\varepsilon), and since u is orientation-preserving, \operatorname{dist}(Du, SO(2)) \le C_0\varepsilon a.e. on H_K.
 * L^p geometric rigidity (p > 2): Because H_K is a scaled copy of the unit regular hexagon H_1, applying the L^p Friesecke–James–Müller inequality (Conti–Schweizer) and scaling yields a rotation Q_K \in SO(2) such that
   
   
   with C_1 independent of K.
 * Morrey embedding: Applying Morrey’s inequality to v(z) = u(z) - Q_K z on H_K (scaled from H_1) cancels the K^{2/p} factor cleanly:
   
   
   Setting b_K = u(0) - Q_K(0) = \phi(0) yields \Vert{}\phi(\lambda) - (Q_K \lambda + b_K)\Vert{} \le C K\varepsilon for all \lambda \in \Lambda_K, with an absolute constant C independent of K.
Closing the induction that builds \phi : \Lambda_K \to X
The subtle step is constructing \phi so that it is injective, orientation-preserving, and closes all mesh cycles without letting the error constant grow exponentially with K. This succeeds provided C K\varepsilon \le 1/4:
 * Base case (m = 1): Since \phi(0) is \varepsilon-good, its six (1+\varepsilon)-neighbors form a hexagon with side lengths in [1, 1+\varepsilon] and angles \pi/3 + O(\varepsilon), defining an injective, orientation-preserving map \phi : \Lambda_1 \to X with positional error O(\varepsilon).
 * Inductive hypothesis (m < K): Assume \phi : \Lambda_m \to X is injective, orientation-preserving, maps adjacent vertices in \Lambda_m to adjacent vertices in G_{1+\varepsilon}(X), and satisfies
   
   
   where C is the fixed scale-invariant FJM–Morrey constant.
 * Inductive step (m \to m + 1): Every boundary vertex \mu \in \partial\Lambda_m is \varepsilon-good (since all vertices in \Lambda_K are \varepsilon-good). Pick any neighbor \nu \in \Lambda_{m-1} of \mu. The already-placed vector \phi(\mu) - \phi(\nu) agrees with Q_m(\mu - \nu) to within 2Cm\varepsilon, so matching the ordered hexagon of (1+\varepsilon)-neighbors around \phi(\mu) to this direction assigns each outer neighbor \lambda \in \Lambda_{m+1} of \mu a candidate vertex p_\mu(\lambda) \in X satisfying
   
   
   For sufficiently small K\varepsilon (so that 2C_2 K\varepsilon < 1):
   * Cycle closing: If \lambda \in \Lambda_{m+1} has two parents \mu_1, \mu_2 \in \partial\Lambda_m, then \Vert{}p_{\mu_1}(\lambda) - p_{\mu_2}(\lambda)\Vert{} \le 2C_2 m\varepsilon < 1. By 1-separation of X, p_{\mu_1}(\lambda) = p_{\mu_2}(\lambda), so \phi(\lambda) is uniquely defined.
   * Injectivity: For distinct \lambda_1, \lambda_2 \in \Lambda_{m+1}, \Vert{}\phi(\lambda_1) - \phi(\lambda_2)\Vert{} \ge 1 - 2C_2 m\varepsilon > 0.
   * All mesh edges & orientation: Every edge of \Lambda_{m+1} has length in [1, 1+\varepsilon], and every new triangle has side lengths in [1, 1+\varepsilon] and positive orientation (agreeing with Q_m).
   * Constant reset: Now apply FJM + Morrey to the entire mesh u : H_{m+1} \to \mathbb{R}^2. This yields a new pair (Q_{m+1}, b_{m+1}) restoring the inductive bound \Vert{}\phi(\lambda) - (Q_{m+1}\lambda + b_{m+1})\Vert{} \le C(m+1)\varepsilon with the same constant C—preventing exponential blowup across layers.
(Note: A root-aligned patch cannot achieve O(K\varepsilon); as shown previously by the logarithmic spiral twist, aligning Q to a single root edge forces \Omega(K\varepsilon\log K) error. The O(K\varepsilon) bound holds strictly for the free-rotation pair (Q_K, b_K).)
Sharpness of O(K\varepsilon)
The uniform dilation f(z) = (1 + \varepsilon)z applied to \Lambda is 1-separated, has six (1+\varepsilon)-neighbors at every vertex, and for any rigid motion z \mapsto Qz + b satisfies


Thus the linear rate O(K\varepsilon) is sharp.
2. The Patch-Radius Exponent: o((n/D)^{1/3}) vs. the Vacancy Obstruction O((n/D)^{1/2})
For n 1-separated sites in a disk of radius R with area deficit D = \pi(R + 1/\sqrt{3})^2 - \frac{\sqrt{3}}{2} n:
 * The Voronoi cap penalty is genuinely linear in \varepsilon: \theta_\varepsilon = \arccos\!\bigl(\frac{\sqrt{3}}{2}(1+\varepsilon)\bigr) = \frac{\pi}{6} - \sqrt{3}\varepsilon + O(\varepsilon^2), and \psi(\theta_\varepsilon) = \Theta(\varepsilon). So \vert{}B_\varepsilon\vert{} = O(D/\varepsilon).
 * The union bound over O(K^2) vertices per ball needs K^2 D / \varepsilon = o(n) (i.e., \varepsilon \gg K^2 D/n), while O(K\varepsilon) = o(1) needs \varepsilon \ll 1/K, yielding K = o((n/D)^{1/3}).
Explicit obstruction at exponent 1/2
No argument can push the guaranteed defect-free (or o(1)-error) patch radius around almost all sites past O((n/D)^{1/2}).
 * Construction: Start with the unit triangular lattice inside D_R and delete D sites arranged on a regular square sub-grid of spacing L \asymp \sqrt{n/D} (for 1 \le D \le n).
 * Each vacancy removes one site and increases the area deficit by \frac{\sqrt{3}}{2} = \Theta(1), so the total deficit is \Theta(D).
 * Every site lies within distance O(\sqrt{n/D}) of a vacancy. Hence no site has a defect-free triangular-lattice patch of radius larger than O((n/D)^{1/2}).
Thus the true best exponent in K = o((n/D)^\alpha) lies in [1/3, 1/2] (and closing the gap from 1/3 to 1/2 requires replacing the uniform union bound with a smarter counting/percolation argument that exploits the spatial distribution of bad sites).
Orientation vs. positional error
On a smooth strain such as f(z) = (1+\varepsilon)z on D_{R/(1+\varepsilon)} (where D \asymp \varepsilon n, so n/D \asymp 1/\varepsilon), the linear bound K\varepsilon = o(1) allows K = o(n/D)—strictly beating 1/2—and the orientation error is 0. Conversely, on the logarithmic spiral twist inside a ball of radius K, the positional error modulo the best rotation Q_K is O(K\varepsilon), while the orientation change of local edge directions between the center and the boundary is \Theta(\varepsilon \log K).
3. Quantitative Microscopic Rigidity for Near-Minimizers of \kappa (Secondary Track)
For the minimum-distance-connected subclass (no lattice or disk shape assumed initially), the same Voronoi cap penalty + Task 1 induction immediately yields microscopic rigidity using only the planar isoperimetric inequality.
Lemma. Let X \subset \mathbb{R}^2 be a finite set of n distinct sites whose minimum-distance graph G_s(X) is connected (s = \min_{i \ne j} \Vert{}x_i - x_j\Vert{} > 0). Suppose


for some \delta \in (0, 1). Then, after rescaling X by 1/s, there is an absolute constant C_1 > 0 such that for every fixed \varepsilon > 0 and K \ge 1 with C K\varepsilon \le 1/4, all but at most C_1 K^2 \frac{\delta}{\varepsilon} n sites are centers of an embedded triangular-lattice patch of radius K with free-rotation positional error at most C K\varepsilon.
Proof. Because G_s(X) is connected, every proper cut has \delta_A = s, so \kappa(X) = h(X)/s. Rescaling by 1/s gives n 1-separated sites inside a convex body P = \operatorname{conv}(X/s) of half-perimeter h(P) = \kappa(X) \le (\sqrt{\pi\sqrt{3}/2} + \delta)\sqrt{n}.
All truncated Voronoi cells W(x) = V(x) \cap B(x, 1/\sqrt{3}) are pairwise disjoint and contained in the outer parallel body P^{(1/\sqrt{3})}. By Steiner’s formula and the planar isoperimetric inequality:


Since \vert{}W(x)\vert{} \ge \frac{\sqrt{3}}{2} for every site and \vert{}W(x)\vert{} \ge \frac{\sqrt{3}}{2} + 2\pi c(\varepsilon) (with c(\varepsilon) = \Theta(\varepsilon)) for every \varepsilon-bad site, the number of \varepsilon-bad sites is at most O((\delta n + \sqrt{n})/\varepsilon). (For \delta \ge n^{-1/2}, this is O(\delta n/\varepsilon).) Applying the union bound over graph balls of radius K (size O(K^2)) and Task 1’s induction completes the proof. \square

