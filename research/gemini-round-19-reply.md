# Gemini round 19 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-19-results.md).

1. The Interior O(E) Estimate and Mesh Construction at K = o(d^{-1/2})
First, verify why the interior bound is genuinely scale-free: on a built, orientation-preserving triangular mesh u : H_K \to \mathbb{R}^2 with vertex edge strains \varepsilon_e = \ell_e - 1 \in [0, \varepsilon_0] and total strain E = \sum_e \varepsilon_e, each triangle T satisfies \vert{}\bar\partial u\vert{}_T\vert{} \le C\varepsilon_T and \operatorname{dist}(Du\vert{}_T, SO(2)) \le C\varepsilon_T.
 * Cauchy transform: For w(z) = -\frac{1}{\pi}\int_{H_K} \frac{\bar\partial u(\zeta)}{\zeta - z}\,dA(\zeta), splitting triangles into those within distance 1 of z (at most O(1) triangles) and those at distance \ge 1 yields \Vert{}w\Vert{}_{L^\infty(\mathbb{C})} \le C\sum_T \vert{}\bar\partial u\vert{}_T\vert{} \le CE everywhere on \mathbb{C}, including up to \partial H_K.
 * Holomorphic remainder: By the nonnegativity of \varepsilon_T, \bigl(\sum_T \varepsilon_T^2\bigr)^{1/2} \le \sum_T \varepsilon_T = E. Applying L^2 Friesecke–James–Müller (FJM) rigidity on H_K gives Q \in SO(2) with \Vert{}Du - Q\Vert{}_{L^2(H_K)} \le CE. Since the Beurling–Ahlfors transform \partial w = S(\bar\partial u) is an L^2(\mathbb{C}) isometry, f := u - w is holomorphic on H_K^\circ and satisfies \Vert{}f' - Q\Vert{}_{L^2(H_K)} \le CE.
 * Interior mean value: For any z \in H_{K/2}, B(z, K/4) \subset H_K, so Cauchy–Schwarz gives \vert{}f'(z) - Q\vert{} \le C E / K. Integrating along segments in H_{K/2} gives \vert{}f(z) - (Qz + b)\vert{} \le CE, and combining with \Vert{}w\Vert{}_{L^\infty} \le CE yields
   
   
   with C completely independent of K.
Can this close mesh construction at K = o(d^{-1/2})?
For K = o(d^{-1/2}), we have K^2 d = o(1). Setting \tau_n := (K^2 d)^{1/2} = o(1), Markov’s inequality gives that for all but o(n) centers x \in X_n, every vertex in the graph ball B_{2K+1}(x) is \varepsilon_0-good (six neighbors in G_{1+\varepsilon_0}) and

Direct single-ball layer induction fails because the O(E) bound on H_{2m} only controls H_m, not the outer boundary \partial H_{2m} where layer 2m+1 attaches.
How to build the mesh without boundary control (planar triangulation of good stars + overlapping interior patches):
 * Local combinatorial structure (zero curvature): Every vertex y \in B_{2K+1}(x) has exactly six (1+\varepsilon_0)-neighbors forming cyclic angles in [\pi/3 - C\varepsilon_0, \pi/3 + C\varepsilon_0]. Connecting each vertex to its six (1+\varepsilon_0)-neighbors produces an immersed, locally embedded triangular complex \mathcal{T} around x in which every interior vertex has degree 6.
 * Developing map from the universal cover: Because every interior vertex has degree 6, the star around every vertex is combinatorially isomorphic to the unit triangular lattice \Lambda. Thus the universal cover of the good region is mapped into \mathcal{T} by a unique local graph isomorphism (developing map) \phi : \Lambda_{2K} \to X_n sending 0 \mapsto x and matching a chosen root frame at x.
 * Why local mesh labels do not wrap or identify distinct lattice sites:
   The danger in the developing map \phi is that two distinct lattice points \lambda_1 \ne \lambda_2 could map to the same site \phi(\lambda_1) = \phi(\lambda_2) (or close enough to violate 1-separation). This is ruled out on any radius-m patch where \phi is already injective by comparing overlapping interior halves:
   * Suppose \phi is injective on every ball of radius 2m centered in \Lambda_{K} (true at the base scale m = O(1) directly from the angle/length bounds of \varepsilon_0-good stars).
   * On the inner half H_m(\lambda) of each patch, the interior O(E) estimate gives a rigid motion T_\lambda(z) = Q_\lambda z + b_\lambda such that
     
   * If two patches \Lambda_m(\lambda) and \Lambda_m(\mu) overlap on a sub-ball of radius m/2, then on that overlap \Vert{}T_\lambda(\zeta) - T_\mu(\zeta)\Vert{} \le 2C\tau_n, which forces
     
   * No wrapping on simply connected balls: Around any closed loop of overlapping patches inside the simply connected ball \Lambda_K, the total discrete holonomy vanishes (every interior triangle is oriented consistently and every interior vertex has degree 6), so the local frames glue into a single consistent immersion. On the scale m where C\tau_n < 1/4, the inner-half error bound immediately gives
     
     
     for distinct \lambda_1, \lambda_2 in the same inner half.
Isolated subtle point (the exact remaining check for doubling m \to 2m): Gluing O(1) overlapping inner halves of radius m only preserves O(\tau_n) error relative to a chain of rigid motions, accumulating an error proportional to the number of patches across a diameter of radius 2m. Keeping the total drift below 1/4 without losing a factor of K requires feeding the glued patch of radius 2m back into the interior O(E) estimate—which requires knowing that \phi is already globally injective on B_{2m} before invoking FJM on H_{2m}. On the full H_{2m}, closing that injectivity step requires only that the local-frame drift across O(1) overlapping patches of radius m stays < 1/4, which holds cleanly when C\tau_n \ll 1 (since doubling the radius only requires a constant number of overlapping radius-m balls, independent of m!).
Therefore, overlapping interior patches close the doubling induction m \to 2m up to K = o(d^{-1/2}), yielding free-rotation positional error O(\tau_n) = O((K^2 d)^{1/2}) = o(1) on H_K for almost all centers x \in X_n.
Note on a boundary counterexample to a full-patch O(E) bound
The Cauchy-transform term w satisfies \Vert{}w\Vert{}_{L^\infty(\mathbb{C})} \le CE all the way up to \partial H_K. Therefore, any failure of a full-patch O(E) bound must come from the holomorphic remainder f = u - w, for which we only have the L^2 gradient bound \Vert{}f' - Q\Vert{}_{L^2(H_K)} \le CE.
On the continuous disk D_K, the holomorphic function


has f'(z) - Q = \frac{E}{\sqrt{\log K}(K + 1 - z)}, so \Vert{}f' - Q\Vert{}_{L^2(D_K)} \asymp E, yet at the boundary point z = K its displacement grows as

(Caveat: This exhibits why the analytic proof step—bounding \Vert{}f - (Q\cdot + b)\Vert{}_{L^\infty(H_K)} from \Vert{}f' - Q\Vert{}_{L^2(H_K)} \le CE—genuinely breaks at the boundary \partial H_K. It is not yet a discrete triangulation counterexample because restricting f to \Lambda_K produces total edge strain \sum_e (\vert{}f'\vert{} - 1) \asymp EK/\sqrt{\log K} \gg E.)
2. Quantitative Rate for the Marked-Incidence Weak-Limit Argument
The weak-limit argument extracting \nu_R \Rightarrow \nu from the empirical measures of rescaled positions and edge vectors is inherently non-quantitative in n without an additional spatial-regularity hypothesis.
Obstruction: The weak convergence \nu_R \Rightarrow \nu relies on compactness (Prokhorov / Banach–Alaoglu) on \overline{D_1} \times A_{a,b}, which yields no convergence rate in n. Concretely, one can take a near-minimizing sequence X_n and apply an arbitrarily slowly varying grain-orientation rotation (or place a fixed small fraction \delta of density deficit in a boundary layer or sparse vacancy pattern at a slowly growing scale L_n \to \infty with L_n = o(\sqrt{n})). The excess \kappa(X_n)/\sqrt{n} - \sqrt{\pi\sqrt{3}/2} can be made arbitrarily small while the finite-n marked-incidence functional lags behind its continuum limit by a rate depending on L_n.
Thus, obtaining an explicit convergence rate in terms of the \kappa-excess \delta alone requires replacing the subsequential weak limit with a direct finite-n quantitative estimate (such as a quantitative stability theorem for the mean-shadow inequality M(E) \ge \sqrt{\pi\vert{}E\vert{}}).

