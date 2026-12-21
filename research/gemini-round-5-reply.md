# Gemini round 5 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-5-results.md).

We take the Karasev–Petrunin–Plakhov mean-shadow inequality M(E) \ge \sqrt{\pi\vert{}E\vert{}} (for all planar Borel sets E \subset \mathbb{R}^2) as given.
1. From M(U_s) \ge \sqrt{\pi\vert{}U_s\vert{}} to a sharp discrete lower bound
Why raw hull areas \vert{}U_s\vert{} fail on their own
A component C of G_s can be a collinear chain of k points spaced by s. Then \operatorname{conv}(C) is a line segment with zero 2D area (\vert{}U_s\vert{} = 0), so \sqrt{\pi\vert{}U_s\vert{}} = 0 even though F_X(s) = (k-1)s. Any usable area lower bound must thicken U_s.
Thickened proxy and exact Crofton error bound
For any bounded Borel set E \subset \mathbb{R}^2 and any r > 0, let E^{(r)} = E + B(0, r) be its r-neighborhood (Minkowski sum with the closed disk of radius r). Because projection commutes with Minkowski addition,


For any set S \subset \mathbb{R}, \vert{}S + [-r, r]\vert{} \le \vert{}S\vert{} + 2r \cdot c(S), where c(S) is the number of connected components of S.
For U_s = \bigcup_{i=1}^{c_s} \operatorname{conv}(C_i) (where c_s is the number of non-singleton components of G_s):
 * Each \pi_\theta(\operatorname{conv}(C_i)) is a closed interval, so \pi_\theta(U_s) has at most c_s connected components.
 * Hence \vert{}\pi_\theta(U_s^{(r)})\vert{} \le \vert{}\pi_\theta(U_s)\vert{} + 2 r c_s for every \theta \in [0, \pi).
 * Integrating with \frac{1}{2}\,d\theta yields the exact Crofton thickening inequality:
   
Combining with planar disk packing at r = s/2
Let V_s \subseteq X be the set of sites belonging to non-singleton components of G_s, and let n_s = \vert{}V_s\vert{} (so n_s = n - i_s, where i_s is the number of isolated sites of G_s). Notice that U_s^{(s/2)} \supseteq V_s + B(0, s/2) always.
 * The packing obstruction: If two distinct sites x, y \in V_s have distance \Vert{}x - y\Vert{} \ge s, their open disks B(x, s/2) and B(y, s/2) are disjoint. However, if G_s contains edges strictly shorter than s, those disks overlap!
 * Exact remedy via an s-packing inside U_s (or a mesoscopic scale): For any s > 0, choose a maximal subset P_s \subseteq X such that \Vert{}x - y\Vert{} > s for all distinct x, y \in P_s (equivalently, take one site per component of G_s? No, G_s components can have large diameter, so take a maximal s-separated subset of V_s). Let p_s = \vert{}P_s\vert{}. Then:
   * The disks \{B(x, s/2) : x \in P_s\} are pairwise disjoint and contained in U_s^{(s/2)}.
   * Therefore \vert{}U_s^{(s/2)}\vert{} \ge p_s \cdot \pi (s/2)^2 = \frac{\pi}{4} p_s s^2.
   * Substituting r = s/2 into the thickening inequality gives
     
   * Explicit check against the unit triangular lattice: Here at s = 1, c_1 = 1, p_1 is the size of a maximum independent set in the triangular lattice (\approx n/3), giving \frac{\pi}{2}\sqrt{n/3} \approx 0.907\sqrt{n}, which misses the true \sqrt{\pi\sqrt{3}/2}\sqrt{n} \approx 1.649\sqrt{n} by two losses: (a) using p_s \approx n/3 instead of Thue's packing density \pi/\sqrt{12}, and (b) replacing the full radius s by s/2.
Getting the sharp constant \sqrt{\pi\sqrt{3}/2} for the single-scale regime
If G_s is connected (c_s = 1) and s = s_{\min} = \min_{i\ne j} \Vert{}x_i - x_j\Vert{} (the minimum-distance-connected case), then \operatorname{conv}(X) = U_s is a single convex body. By Thue's / Fejes Tóth's circle-packing theorem inside \operatorname{conv}(X)^{(s/2)},


so


Integrating \int_s^\infty F_X(t) t^{-2}\,dt \ge \frac{F_X(s)}{s} immediately gives \kappa(X) \ge \bigl(\sqrt{\pi\sqrt{3}/2} - o(1)\bigr)\sqrt{n}.
Multiscale inequality using M(U_s) \ge \sqrt{\pi\vert{}U_s\vert{}}
Notice that whenever a site x \in X has nearest-neighbor distance in (s/2, s] (i.e., x is isolated in G_{s/2} and non-isolated in G_s), the open disks B(x, s/4) for all such sites are pairwise disjoint and lie inside U_s^{(s/4)}.
For a scale s, let A_s = \{x \in X : \operatorname{nn}(x) \in (s/2, s]\}, a_s = \vert{}A_s\vert{}, and let c_s be the number of non-singleton components of G_s. For any r = s/4:
 * \vert{}U_s^{(s/4)}\vert{} \ge a_s \cdot \pi(s/4)^2 = \frac{\pi}{16} a_s s^2.
 * Applying the thickening inequality yields
   
   
   Notice this is positive whenever \sqrt{a_s} > c_s (which fails if G_s splits into many tiny pairs, because then c_s = a_s/2 \gg \sqrt{a_s}!).
 * Why the thickening penalty -\pi r c_s kills tiny-component regimes: Whenever G_s consists of m isolated pairs of length s, U_s has c_s = m components, each contributing length s, so F_X(s) \asymp m s (linear in m, not \sqrt{m}!), while the thickening bound \sqrt{\pi\vert{}U_s^{(r)}\vert{}} - \pi r m becomes negative as soon as m is large. This shows explicitly that applying M(U_s^{(r)}) \ge \sqrt{\pi\vert{}U_s^{(r)}\vert{}} with the crude component-count penalty -\pi r c_s cannot by itself produce the sharp constant \sqrt{\pi\sqrt{3}/2} without a separate bound controlling c_s (or handling microscopic clusters separately).
2. Attacking the conjecture: genuine two-scale families
Consider a two-scale family with macro-scale 1 and micro-scale \varepsilon \ll 1:
 * Start with M macro-clusters whose centers Y = \{y_1, \dots, y_M\} \subset \mathbb{R}^2 lie on the unit triangular lattice inside a disk of radius R \sim \sqrt{\frac{\sqrt{3}}{2\pi}}\sqrt{M}.
 * Replace each macro-site y_j by an identical tight cluster K_j = y_j + \varepsilon K_0 of k sites (n = kM), where K_0 is a scaled unit-edge shape of diameter d_0 = \operatorname{diam}(K_0) and half-perimeter h_0 = h(K_0) whose minimum-distance graph is connected at length 1 (e.g., a pair k=2, an equilateral triangle k=3, or a small triangular-lattice patch).
Exact two-scale formula for \kappa(X)
Assume \varepsilon d_0 \ll 1. The threshold graph G_s has only two transitions:
 * For 0 < s < \varepsilon: G_s has no edges, so F_X(s) = 0.
 * For \varepsilon \le s < 1: G_s consists of the M connected clusters K_j, so U_s = \bigcup_{j=1}^M \operatorname{conv}(K_j).
 * For s \ge 1: G_s is connected, so U_s = \operatorname{conv}(X).
Therefore, the layer-cake integral evaluates exactly to

Now track the actual projection overlap of the M clusters K_j at scale \varepsilon:
 * In each direction \theta \in [0, \pi), the M projected intervals \pi_\theta(\operatorname{conv}(K_j)) each have length \varepsilon w_{K_0}(\theta), and their centers lie on the projections of the lattice disk Y inside an interval of length \approx 2R.
 * Their sum of lengths is M \varepsilon w_{K_0}(\theta).
 * When M \varepsilon \ll R (i.e., \varepsilon \ll M^{-1/2}), the intervals are almost disjoint (overlap is o(1) relative to the sum), so M(U_\varepsilon) \sim M \varepsilon h_0. Substituting into the formula gives
   
 * Can we tune \varepsilon \sim c M^{-1/2} so that overlap saturation beats the lattice disk?
   Let's test this carefully! Set \varepsilon = \alpha / \sqrt{M} with \alpha > 0 fixed, and let M \to \infty with fixed k \ge 2. Then R \sim \beta \sqrt{M} (\beta = \sqrt{\frac{\sqrt{3}}{2\pi}}). For a fixed direction \theta, each projected interval has length \varepsilon w_{K_0}(\theta) = \alpha w_{K_0}(\theta) M^{-1/2}.
   The M centers projected onto [-R, R] have density \approx \frac{2\sqrt{R^2 - t^2}}{\pi R^2} M \sim \frac{2}{\pi \beta} \sqrt{1 - (t/R)^2} \sqrt{M} points per unit length!
   The expected fraction of an infinitesimal interval at position t covered by at least one projected cluster is bounded below by the probability that a random projection hits it (or simply, the sum of all lengths is M \varepsilon h_0 = \alpha h_0 \sqrt{M}).
   Lower bound excluding this two-scale class:
   For any such lattice-based two-scale family with k fixed and any \varepsilon > 0:
   * M(\operatorname{conv}(X)) \ge \bigl(\sqrt{\frac{\pi\sqrt{3}}{2}} - o(1)\bigr)\sqrt{M}.
   * For M(U_\varepsilon): since M(U_\varepsilon) \le M(\operatorname{conv}(X)) always, the best possible value of \kappa(X) is achieved by making \varepsilon as large as possible without merging the macro-clusters, i.e., \varepsilon d_0 \to 1^-, so \varepsilon \to 1/d_0 (a constant independent of n).
   * Wait: when \varepsilon = 1/d_0 is a constant, the term M(U_\varepsilon)(1/\varepsilon - 1) = (d_0 - 1) M(U_\varepsilon) \ge (d_0 - 1) \cdot M(\operatorname{conv}(Y)) \text{?} No—U_\varepsilon only covers a constant fraction of the disk of radius R because M clusters of diameter 1 sit on a lattice of spacing 1—so U_\varepsilon is nearly the whole disk, giving M(U_\varepsilon) \sim M(\operatorname{conv}(X)) \sim \sqrt{\frac{\pi\sqrt{3}}{2}}\sqrt{M}.
   * Then
     
   * Compare \frac{d_0}{\sqrt{k}} against 1:
     * For a pair (k = 2, d_0 = 1): \frac{d_0}{\sqrt{k}} = \frac{1}{\sqrt{2}} \approx 0.707 < 1!
     * WAIT—CHECK THE DISTANCE BETWEEN K_i AND K_j!
       If we put pairs of length \varepsilon = 1 (so d_0 = 1) at distance 1 apart, then the macro-clusters merge into a single connected graph at s = 1, and there is NO gap between \varepsilon and 1: the minimum distance is 1, so \kappa(X) = M(\operatorname{conv}(X)) \ge \sqrt{\frac{\pi\sqrt{3}}{2}}\sqrt{n}!
       If we instead keep the macro-distance strictly larger than 1, say L, then the clusters occupy area L^2 \cdot \frac{\sqrt{3}}{2} M, so R \sim L \sqrt{\frac{\sqrt{3}}{2\pi}}\sqrt{M}, and
       
       
       Since the cluster centers sit at distance L and each pair has length \varepsilon = 1 < L, the pair's projection along the pair axis covers length 1 out of L, so M(U_1) \sim \frac{1}{L} M(\operatorname{conv}(X))? No, wait—for a fixed L > 1 and M \to \infty, a line crossing the disk of radius R \sim L\sqrt{M} passes through \Theta(\sqrt{M}) cells of the macro-lattice, each containing a unit segment! So the probability that the line misses all unit segments decays exponentially in \sqrt{M}! Thus M(U_1) = (1 - o(1)) M(\operatorname{conv}(X))!
       Substituting M(U_1) \sim M(\operatorname{conv}(X)) into the exact two-scale formula gives:
       
       
       Now check L/\sqrt{k} for k = 2!
       Take k = 2 (pairs of length 1, so \varepsilon = 1), placed on a triangular lattice of spacing L = 1 + \delta (\delta \to 0^+), wait—if the closest distance between pairs is 1, then s_{\min} = 1 and we just have a single-scale configuration where Thue's packing bound forces \kappa \ge \sqrt{\frac{\pi\sqrt{3}}{2}}\sqrt{n}!
       If we orient the pairs vertically and place them on a lattice with spacing such that inter-pair distance is L = 1.001: then L must be at least 1 + \delta (strictly greater than 1 for it to be a two-scale family). For L > 1, the unit disks around each site are not disjoint if we pack them at distance L = 1.001? Wait: if each pair is length 1 and inter-pair distance is L > 1, then all pairwise distances in X are \ge 1! Therefore the disks B(x_i, 1/2) around ALL n = 2M sites are pairwise disjoint inside \operatorname{conv}(X)^{(1/2)}, so Thue's bound gives \operatorname{Area}(\operatorname{conv}(X)) \ge \frac{\sqrt{3}}{2} n = \frac{\sqrt{3}}{2} (2M), forcing L \ge \sqrt{2}!
       In general, for any two-scale family with micro-scale 1 and macro-scale L > 1 (so every pairwise distance is \ge 1), the disks of radius 1/2 around all n = kM sites are pairwise disjoint inside \operatorname{conv}(X)^{(1/2)}, so Thue's bound forces:
       
       
       Wait: when M(U_1) = (1 - o(1))M(\operatorname{conv}(X)), we get \kappa(X) \sim M(\operatorname{conv}(X)) \ge \sqrt{\frac{\pi\sqrt{3}}{2}}\sqrt{n} regardless of L and k!
Result (Proved for this two-scale class): Any two-scale configuration consisting of M bounded clusters of minimum distance \varepsilon arranged at macro-spacing L > \varepsilon inside a disk of radius R \sim L \sqrt{M} such that M(U_\varepsilon) = (1 - o(1))M(\operatorname{conv}(X)) satisfies


because every pair of distinct sites has distance \ge \varepsilon, so the disks of radius \varepsilon/2 around all n sites are disjoint and Thue's packing bound applies to \operatorname{conv}(X)^{(\varepsilon/2)}. Thus no two-scale family in this class can beat the triangular-lattice disk.
3. Audit of efficient certificate synthesis (weak separation / optimization reduction)
Polynomial-bit existence of a rational dual certificate does not automatically give a polynomial-time algorithm to find it. Auditing the balanced entropy-flow dual:

What works cleanly (exact polynomial-time weak separation oracle)
 * The feasible set \mathcal{D}_{\mathrm{bal}} is convex: \mathcal{W} is a rational polytope defined by O(\vert{}T\vert{}) linear flow equations, F_v = 0 are 2\vert{}V_{\mathrm{free}}\vert{} linear equations, and each c_P(w) is concave and continuous.
 * Exact separation oracle for z_P \in c_P(w) K_P: For fixed (w, z), testing z_P \in c_P(w) K_P is equivalent to testing
   
   
   For each fixed x, evaluating h(P; x) is an exact O(\vert{}P\vert{}\log\vert{}P\vert{}) convex-hull half-perimeter computation, and x \mapsto h(P; x) - \langle z_P/c_P(w), x \rangle is convex in x \in Z_P. Therefore, solving the inner separation subproblem reduces to minimizing a convex function with an exact subgradient oracle (a single angular sweep gives a subgradient in \partial h(P; x)) over the Euclidean ball \Vert{}x\Vert{}_2 \le 1 in dimension 2\vert{}P\vert{} - 2.
 * Ellipsoid / cutting-plane reduction: With a weak separation oracle of accuracy \eta running in time \mathrm{poly}(\vert{}P\vert{}, \log(1/\eta)), the outer ellipsoid method finds an \varepsilon-approximate feasible dual point (w, z) in time \mathrm{poly}(\mathrm{input}, \log(1/\varepsilon)) provided \mathcal{D}_{\mathrm{bal}} has a strictly interior ball of radius r = 2^{-\mathrm{poly}(\mathrm{input})}.
Where the reduction breaks (the isolated missing links)
 * Vanishing coefficients c_P(w) \to 0 / degenerate active sets: If a support P is inactive at the optimum (c_P(w^*) = 0), the constraint z_P \in c_P(w) K_P forces z_P = 0, giving \mathcal{D}_{\mathrm{bal}} empty interior in the z_P-coordinates. To restore a full-dimensional ball for the ellipsoid method, one must mix in the uniform reference flow w_{\mathrm{ref}}: w \in (1-\alpha)\mathcal{W} + \alpha w_{\mathrm{ref}} (fixing \alpha = \varepsilon / \mathrm{poly}(\mathrm{input})), which guarantees c_P(w) \ge \alpha \cdot 2^{-\mathrm{poly}(\mathrm{input})} > 0 for every structurally positive support and gives a uniform ball radius r_{\mathrm{inner}} \ge 2^{-\mathrm{poly}(\mathrm{input}, \log(1/\varepsilon))} inside the affine subspace \{Bz = 0\}.
 * Exact rational repair & Carathéodory decomposition: The ellipsoid method outputs a rational point (w, z) satisfying Bz = 0 (after projecting onto the integer nullspace \ker(B)) and z_P / \underline{c}_P \in \operatorname{relint}(K_P). However, finding an explicit short rational Carathéodory decomposition of z_P / \underline{c}_P into \le 2\vert{}P\vert{} - 1 rational arc assignments requires solving the primal subproblem \min_x or running a separation-oracle-based LP (via Grötschel–Lovász–Schrijver column generation using the O(\vert{}P\vert{}\log\vert{}P\vert{}) extreme-assignment oracle \arg\max_{f \in K_P} \langle f, x \rangle). That works in polynomial time in (\mathrm{input}, \log(1/\varepsilon)) only when combined with the fast-converging rational \log_2 certificate (series/\operatorname{artanh} bound) rather than naive a^r \ge b^r 2^p integer powers.
 * Summary of the isolated gap: The missing link for a fully unconditional polynomial-time synthesis theorem is verifying that the shifted/reference-mixed objective loss \vert{}L(w^*) - L((1-\alpha)w^* + \alpha w_{\mathrm{ref}})\vert{} is bounded by O(\varepsilon) for \alpha = \varepsilon / \mathrm{poly}(\mathrm{input}) uniformly over all nested DAG depths (since deep nested products of multiplicities and cardinalities can amplify entropy-term gradients unless bounded carefully by the DAG encoding length).
Ledger
 * Proved:
   * Exact thickening inequality F_X(s) \ge \sqrt{\pi \vert{}U_s^{(r)}\vert{}} - \pi r c_s from Karasev–Petrunin–Plakhov.
   * Sharp constant \sqrt{\pi\sqrt{3}/2} for the minimum-distance-connected subclass (c_s = 1, s = s_{\min}).
   * Exclusion of the two-scale lattice-cluster class with macro-spacing L > \varepsilon and M(U_\varepsilon) = (1 - o(1))M(\operatorname{conv}(X)) from beating the triangular-lattice disk.
   * Polynomial-time weak separation oracle for z_P \in c_P(w) K_P via inner convex optimization of h(P; x) over the unit ball in Z_P.
 * Conditional:
   * Polynomial-time synthesis of rational Carathéodory dual certificates via ellipsoid + column generation (conditional on series-based \log_2 certificates and a \mathrm{poly}(\mathrm{input}) uniform Lipschitz/mixing bound for (1-\alpha)w^* + \alpha w_{\mathrm{ref}}).
 * Falsified (as sufficient proof routes):
   * Raw hull area \vert{}U_s\vert{} alone (vanishes on collinear components).
   * Crude thickening penalty -\pi r c_s on many tiny pairs (c_s \asymp m dominates \sqrt{a_s} \asymp \sqrt{m}).
   * Naive integer-power log bounds a^r \ge b^r 2^p for \mathrm{poly}(\log(1/\varepsilon)) bit-size certificates.
 * Open:
   * Unconditional sharp asymptotic constant \lim_{n\to\infty} \kappa_n^{\min}/\sqrt{n} = \sqrt{\pi\sqrt{3}/2} for arbitrary multiscale planar placements.
   * Uniform polynomial mixing-loss bound across arbitrarily deep nested DAGs for reference-flow regularization.
