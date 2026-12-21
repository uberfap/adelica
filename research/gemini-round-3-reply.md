# Gemini round-three mathematical review

Archived from the user-supplied reply. Some display equations in the supplied text appear as blank lines; consult the [checked research notes](spectral-tensor-geometry-round-3-results.md) for restored formulas, corrections and status. This is not a novelty, execution or implementation claim.

Methodological note: I do not have live web access or code execution in this session, so I did not inspect the live GitHub branch or preprint and did not run numerical code. All proofs, explicit constants, and audits below are derived strictly from the self-contained model in your prompt.
1. Audit of the Dyadic MST + Crofton Second-Moment Proof — PROVED
Your Section 5 argument is completely sound, survives all distance ties and degeneracies, and establishes the stronger multiscale lower bound


unconditionally for every placement of n \ge 2 distinct planar sites.
1.1. Rigorous verification of every step
 * Threshold equivalence & layer-cake identity. For any line L not passing through a site, d_X(L) \le t iff some edge of G_t crosses L iff L splits some connected component of G_t (by following any path in that component between opposite sides of L). By Tonelli’s theorem on \frac{1}{a} = \int_0^\infty \mathbf{1}_{a \le t}\,\frac{dt}{t^2}, \kappa(X) = \int_0^\infty F_X(t)\,t^{-2}\,dt.
 * Dyadic separation (handling ties cleanly). Fix r > 0 and let G_{<r} be the graph of all pairs at distance strictly less than r. By the MST cycle property, the edges of M of length < r form a spanning forest of each connected component of G_{<r} (if u, v are connected in G_{<r}, any edge of length \ge r on their M-path would induce a cut crossed by an edge of G_{<r}, contradicting optimality of M). Contracting the components of G_{<r} turns E_r = \{e \in M : r \le \ell_e < 2r\} into a simple forest on the contracted vertices with m = \vert{}E_r\vert{} edges. Rooting each component and choosing for each non-root contracted vertex the endpoint x_i of its parent edge e_i = [x_i, y_i] yields:
   * m distinct sites x_1, \dots, x_m in distinct components of G_{<r}, so D_{ij} = \Vert{}x_i - x_j\Vert{} \ge r for all i \ne j (even with equal-length ties, because < r is strict);
   * segments e_i = [x_i, y_i] of lengths \ell_i \in [r, 2r) whose interior-crossing lines \mathcal{L}_i satisfy d_X(L) \le \ell_i < 2r.
 * Explicit Pairwise Overlap Lemma. For any i \ne j with D_{ij} = \Vert{}x_i - x_j\Vert{} \ge r:
   * If D_{ij} \le 4r, then trivially \mu(\mathcal{L}_i \cap \mathcal{L}_j) \le \mu(\mathcal{L}_i) = \ell_i < 2r \le \frac{8r^2}{D_{ij}} < \frac{4\pi r^2}{D_{ij}}.
   * If D_{ij} > 4r, both segments lie in closed disks B(x_i, 2r) and B(x_j, 2r). Any line L_{\theta, t} meeting both disks satisfies \vert{}\langle x_i - x_j, u_\theta \rangle\vert{} \le 4r, so the angle \phi \in [0, \pi/2] between u_\theta and (x_j - x_i)^\perp satisfies \frac{2}{\pi}\phi \le \sin\phi \le \frac{4r}{D_{ij}}. Thus the admissible angles \theta \in [0, \pi) have measure at most 2 \cdot \frac{2\pi r}{D_{ij}} = \frac{4\pi r}{D_{ij}}. For each fixed \theta, the offsets t hitting segment e_i form an interval of length at most \ell_i < 2r. Therefore
     
     
     In both cases, \mu(\mathcal{L}_i \cap \mathcal{L}_j) \le \frac{4\pi r^2}{D_{ij}}.
 * Explicit Packing Bound. Fix i and sort the remaining m - 1 distances as D_1 \le \dots \le D_{m-1}. The k + 1 disjoint open disks B(x_j, r/2) lie inside B(x_i, D_k + r/2), so area comparison gives D_k \ge \frac{r}{2}(\sqrt{k+1} - 1). For k \ge 3, \sqrt{k+1} - 1 \ge \frac{1}{2}\sqrt{k+1} \ge \frac{1}{2}\sqrt{k}, so D_k \ge \frac{r}{4}\sqrt{k}; for k \in \{1, 2\}, D_k \ge r. Hence
   
   
   (and for m \in \{2, 3\}, the LHS is at most 2/r < 8\sqrt{m}/r). Summing over i yields \sum_{i \ne j} D_{ij}^{-1} \le \frac{8}{r} m^{3/2}.
 * Second-moment conclusion. With N(L) = \sum_{i=1}^m \mathbf{1}_{\mathcal{L}_i}(L):
   
   
   Cauchy–Schwarz gives F_X(2r) \ge \frac{(mr)^2}{(2+32\pi)rm^{3/2}} = \frac{r}{2+32\pi}\sqrt{m}. Integrating over the disjoint intervals [2r_j, 4r_j):
   
(Note on equality/near-equality: Because \sum_j \sqrt{m_j} \asymp \sqrt{n} forces almost all MST edges into O(1) dyadic scales, any placement achieving \kappa(X) = \Theta(\sqrt{n}) cannot spread its MST edges uniformly across \Omega(\log n) scales.)
1.2. Higher-dimensional generalization — PROVED: \kappa_n^{\min}(\mathbb{R}^d) = \Theta_d(n^{1/d})
Let \mu_d be the Crofton hyperplane measure on S^{d-1} \times \mathbb{R} normalized so that the measure of hyperplanes separating two points equals their Euclidean distance. For any two segments e_i, e_j \subset \mathbb{R}^d of length < 2r with D_{ij} = \Vert{}x_i - x_j\Vert{} \ge r:
 * The condition \vert{}\langle x_i - x_j, u \rangle\vert{} \le 4r defines an equatorial band on S^{d-1} of measure O_d(r / D_{ij}) in every dimension d \ge 2 (independent of d in the exponent!).
 * For each admissible normal u \in S^{d-1}, the 1D offset interval hitting e_i has length at most \ell_i < 2r.
Thus \mu_d(\mathcal{L}_i \cap \mathcal{L}_j) \le C_d r^2 / D_{ij} holds for all d \ge 2. By d-dimensional ball packing, D_k \ge c_d r k^{1/d}, so


Integrating over dyadic scales and using \sum_j m_j^{1/d} \ge \bigl(\sum_j m_j\bigr)^{1/d} = (n - 1)^{1/d} gives \kappa(X) \ge c_d(n-1)^{1/d}. The unit d-dimensional integer grid (n = m^d, \delta_A = 1 for all cuts, normalized mean width \Theta_d(m)) supplies the matching upper bound \kappa_n^{\min}(\mathbb{R}^d) = O_d(n^{1/d}).
1.3. Status of the sharp leading constant \sqrt{\pi\sqrt{3}/2} — OPEN
The triangular-lattice disk upper bound \kappa_n^{\min} \le \bigl(\sqrt{\pi\sqrt{3}/2} + o(1)\bigr)\sqrt{n} and the lower bound \Omega(\sqrt{n}) are both proved. Closing the constant gap to prove (or refute) \lim_{n\to\infty} \kappa_n^{\min}/\sqrt{n} = \sqrt{\pi\sqrt{3}/2} remains open. The natural path forward is to show that any placement with \kappa(X) = O(\sqrt{n}) can be pruned to (1 - o(1))n points at a single dominant scale where Thue’s densest circle packing bound applies directly.
2. Audit of Quantitative Rigidity (Section 7) — PROVED
Every step of your deficit inequality


is valid. Checking the two subtle steps:
 * Steiner deficit comparison: Let a, b realize D = \Vert{}a - b\Vert{}, pick c at distance H \ge w/2 from line ab, and set Y = \{a, b, c\}. The minimal subtree M_Y \subseteq M spanning Y has L(M_Y) \ge F(Y), and each remaining edge of M \setminus M_Y increases the convex-hull half-perimeter by at most its length, so L(M) - h(X) \ge F(Y) - h(Y).
 * Altitude bound in the < 120^\circ case: Let O be the Fermat point with arms u \ge v \ge z > 0. The longest side ab joins the endpoints of arms u and v, so \angle aOb = 120^\circ and \angle Oab + \angle Oba = 60^\circ. Hence d(O, ab) = v\sin(\angle Oba) < v, and the triangle inequality gives H = d(c, ab) \le d(c, O) + d(O, ab) \le z + v. Combined with (u+v) - \sqrt{u^2+uv+v^2} \ge \frac{uv}{2(u+v)}, this gives F(Y) - h(Y) \ge \frac{v+z}{8} \ge \frac{H}{8} \ge \frac{H^2}{8D} \ge \frac{w^2}{32D}.
 * Obtuse (\ge 120^\circ) case: F(Y) - h(Y) \ge \frac{\sqrt{D^2 + 4H^2} - D}{2} = \frac{2H^2}{\sqrt{D^2+4H^2}+D} \ge \frac{H^2}{2D} \ge \frac{w^2}{8D} (stronger than w^2/(32D)).
 * Optimality of exponent \alpha = 2 — PROVED. For the thin isosceles triangle X_\epsilon = \{(-1,0), (0,\epsilon), (1,0)\} (D = 2, w = \epsilon),
   
   
   Thus the exponent 2 is sharp, and the optimal universal constant c_* satisfies \frac{1}{32} \le c_* \le 2.
3. Complete Rational Certificate Theorem (Section 13) — PROVED (with rational arc mixtures)
Every detail required in Section 13.5 closes cleanly in the unrestricted rational mixture model:
 * Singleton & inactive supports: Supports with \vert{}P\vert{} = 1 have Z_P = \{0\}, K_P = \{0\}, h(P;x) \equiv 0, and contribute nothing to free-site balance. Supports with c_P(w^*) = 0 are assigned z_P = 0.
 * Explicit relative-interior radius \rho_P for \vert{}P\vert{} = m \ge 2: For any x \in Z_P = \{x \in (\mathbb{R}^2)^P : \sum_{v\in P} x_v = 0\} with \Vert{}x\Vert{}_2 = 1, there exists v^* \in P with \Vert{}x_{v^*}\Vert{}_2 \ge 1/\sqrt{m}. Because the barycenter of P is 0, not all points of P can lie in the open ball B(x_{v^*}, \Vert{}x_{v^*}\Vert{}_2), so there exists u \in P with \Vert{}x_{v^*} - x_u\Vert{}_2 \ge \Vert{}x_{v^*}\Vert{}_2 \ge 1/\sqrt{m}. Hence
   
 * Explicit Hausdorff convergence of rational inner polytopes: Let \Theta_N = \{\theta_0 < \theta_1 < \dots < \theta_{N-1} < \theta_N = \theta_0 + 2\pi\} have rational unit vectors u_{\theta_k} \in \mathbb{Q}^2 \cap S^1 (dense via stereographic projection) and mesh \eta_N = \max_k (\theta_{k+1} - \theta_k). Let K_{P,N} = \operatorname{conv}(\mathcal{A}_{P,N}) \subseteq K_P be the rational polytope of all piecewise-constant site assignments \sigma : \Theta_N \to P with integrated force f(\sigma)_v = \frac{1}{2}\sum_{k:\,\sigma(k)=v}(u_{\theta_{k+1}}^\perp - u_{\theta_k}^\perp) \in \mathbb{Q}^2. For any x \in Z_P with \Vert{}x\Vert{}_2 = 1 (so \Vert{}x_v\Vert{}_2 \le 1) and any \theta \in [\theta_k, \theta_{k+1}), choosing v_k \in \arg\max_{v\in P} \langle x_v, u_{\theta_k}\rangle gives
   
   
   Integrating over [0, 2\pi) with factor \frac{1}{2} yields h(P; x) - h_{K_{P,N}}(x) \le \frac{1}{2}\sum_k (\theta_{k+1} - \theta_k)^2 \le \pi \eta_N, hence
   
 * Completion of Steps A–G: Starting from an optimal real dual solution (w^*, z^*):
   * Shrink z^* \mapsto (1 - \delta)z^* (retaining exact balance Bz = 0 and losing \le \varepsilon/4). Every active support (c_P(w^*) > 0) gains relative-interior margin at least \delta c_P(w^*)/\sqrt{\vert{}P\vert{}}.
   * Because the flow polytope \mathcal{W} is rational, choose w \in \mathcal{W} \cap \mathbb{Q}^d close enough to w^* that c_P(w) > (1-\delta/2)c_P(w^*) for all active P, then certify rational lower bounds (1-\delta/2)c_P(w^*) \le \underline{c}_P \le c_P(w) using exact integer power inequalities a^r \ge b^r 2^p for every \log_2 term.
   * Choose mesh \eta_N < \frac{\delta}{4\pi\sqrt{\vert{}P\vert{}}} for all active P, so (1-\delta)z_P^* remains strictly in \operatorname{relint}(\underline{c}_P K_{P,N}) with uniform margin r_{\min} > 0.
   * Round (1-\delta)z^* inside the rational nullspace \mathcal{N} = \{z \in \prod_{P\text{ active}} Z_P : Bz = 0\} to a rational z within \min(r_{\min}, \varepsilon/(4\max_v \Vert{}a_v\Vert{}_2)) (losing \le \varepsilon/4 and preserving Bz = 0 exactly over \mathbb{Q}).
   * By Carathéodory’s theorem in \dim Z_P = 2\vert{}P\vert{} - 2, express each rational point z_P/\underline{c}_P \in K_{P,N} as a rational convex combination of at most 2\vert{}P\vert{} - 1 rational arc assignments from \mathcal{A}_{P,N}.
   * Pick a distinct rational primal placement x_\varepsilon within \varepsilon/4 of the relaxed minimum by continuity of S and density of distinct rational placements.
Effective complexity note: A uniform polynomial bit-size bound in \operatorname{poly}(\text{input}, \log(1/\varepsilon)) is open in general; the bottleneck in the uniform-mesh proof above is that \eta_N = O(\delta/\sqrt{\vert{}P\vert{}}) can grow polynomially in 1/\varepsilon unless the construction is replaced by an adaptive approximation of only the 2\vert{}P\vert{} - 1 exposed extreme assignments used by an optimal dual witness.
4. Concise Status Summary of Remaining Priorities
 * Single-assignment rational arc completeness (Section 14): OPEN (for general k \ge 3 supports without convex mixtures; rational mixtures of at most 2\vert{}P\vert{}-1 assignments suffice).
 * Exact polynomial-time computation of \kappa(X) (Section 9): PROVED in O(n^2 \log n)–O(n^3) time via angular sweep of the \le \binom{n}{2} pairwise swap events, analytically integrating K(\theta) = \langle b, u_\theta\rangle between consecutive events.
 * Three-wire benchmark (a = 20{,}568{,}311, b = 100{,}000{,}000, Section 16): Exact rational identities (unit norm, probability normalization, free-site force balance) are proved; quadratic convergence S(t^*) - L(v) = \frac{1}{2}\vert{}L''(v^*)\vert{}(v - v^*)^2 + O(\vert{}v - v^*\vert{}^3) is proved; the 40-digit numerical values remain unexecuted in this session.
 * Higher-dimensional & abstract cut-metric fixed-placement theorem (Section 3.6): PROVED verbatim for any finite cut metric (V, d, \mu) with \sup_{T:S>0} I/S = \sum_A \mu_A/\delta_A \le n - 1.
