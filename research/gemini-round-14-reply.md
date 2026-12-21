# Gemini round 14 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-14-results.md).

Status: Proved. For every fixed radius R > 0 and every \eta > 0, all but o(n) sites x_0 \in X_n have the property that, after a suitable rotation around x_0, the shifted packing \widetilde{X} = \rho_0(X_n - x_0) agrees with the unit triangular lattice \Lambda = \mathbb{Z} + \mathbb{Z}\omega (\omega = e^{i\pi/3}) on the closed disk \overline{B(0, R)} to within positional error \eta—with no extra sites anywhere inside \overline{B(0, R)}, and with exact cardinality matching whenever no point of \Lambda lies on the boundary circle \partial B(0, R).
Step 1: Quantitative Geometry of a Single \varepsilon-Good Site
Fix \varepsilon > 0 small enough that 2(1+\varepsilon)\sin(\pi/7) < 1 (for instance, \varepsilon < 0.15). In any 1-separated planar packing X_n, consider the distance-threshold graph G_{1+\varepsilon}(X_n) connecting pairs at distance \le 1+\varepsilon.
 * Universal degree bound \le 6: If a site x had 7 neighbors in G_{1+\varepsilon}(X_n), some consecutive pair y, y' around x would form an angle \alpha \le 2\pi/7, and the Law of Cosines would give
   
   
   Since \cos(2\pi/7) > 0, the right-hand side is maximized on [1, 1+\varepsilon]^2 at d = d' = 1+\varepsilon? Wait: check the partial derivative with respect to d: 2d - 2d'\cos(2\pi/7) > 0 since d \ge 1 and d'\cos(2\pi/7) \le (1+\varepsilon)\cos(2\pi/7) < 1. So indeed
   
   
   contradicting 1-separation. Thus every vertex of G_{1+\varepsilon}(X_n) has degree at most 6.
 * Almost-regular hexagon: Call a site x \in X_n \varepsilon-good if it has exactly six neighbors y_1, \dots, y_6 in G_{1+\varepsilon}(X_n), ordered cyclically around x. Writing d_j = \Vert{}y_j - x\Vert{} \in [1, 1+\varepsilon] and \alpha_j = \angle y_j x y_{j+1} (indices mod 6), 1-separation \Vert{}y_j - y_{j+1}\Vert{} \ge 1 and the Law of Cosines give
   
   
   Hence there is a function \delta(\varepsilon) = O(\varepsilon) (\delta(\varepsilon) \to 0 as \varepsilon \to 0^+) such that \alpha_j \ge \frac{\pi}{3} - \delta(\varepsilon) for all j. Because \sum_{j=1}^6 \alpha_j = 2\pi, every angle also satisfies
   
   
   Consequently, rotating around x so that y_1 - x lies on the positive real axis aligns all six vectors y_j - x with the sixth roots of unity \omega^{j-1} to within error O(\varepsilon).
Step 2: Almost All Sites Are (K, \varepsilon)-Good
For a target radius R > 0, choose the integer graph-radius


so that the graph ball \Lambda_{K-1} in \Lambda contains \Lambda \cap \overline{B(0, R + 1/2)}.
Define a site x_0 \in X_n to be (K, \varepsilon)-good if every site reachable from x_0 in at most K steps in G_{1+\varepsilon}(X_n) is \varepsilon-good.
By hypothesis (and the previous density-penalty theorem), the set B_\varepsilon of \varepsilon-bad sites satisfies \vert{}B_\varepsilon\vert{} = o(n) for every fixed \varepsilon > 0. Since G_{1+\varepsilon}(X_n) is undirected and has maximum degree at most 6, each bad site b \in B_\varepsilon lies within graph distance K of at most


sites. Therefore, the number of (K, \varepsilon)-bad sites is at most \frac{6^{K+1}-1}{5}\vert{}B_\varepsilon\vert{} = o(n).
Step 3: Propagation by Induction on Graph Distance
Let x_0 \in X_n be (K, \varepsilon)-good. Translate and rotate X_n about x_0 to form \widetilde{X} = \rho_0(X_n - x_0) so that x_0 \mapsto 0 and one of its six (1+\varepsilon)-neighbors lies on the positive real axis.
Claim. For sufficiently small \varepsilon = \varepsilon(K, \eta) > 0, there exists an injective map \phi : \Lambda_K \to \widetilde{X} such that \phi(0) = 0 and


with \phi mapping adjacent lattice points to adjacent vertices in G_{1+\varepsilon}(\widetilde{X}).
Proof (induction on graph depth m = 0, 1, \dots, K).
 * m = 0, 1: Set \phi(0) = 0. By Step 1, the six (1+\varepsilon)-neighbors of 0 match \omega^0, \dots, \omega^5 with error \eta_1 = O(\varepsilon).
 * m \to m+1 (1 \le m < K): Let \lambda \in \Lambda have graph depth m+1. Pick a neighbor \mu \in \Lambda_m of \lambda and a neighbor \nu \in \Lambda_{m-1} of \mu. By induction, \phi(\mu) and \phi(\nu) are defined, adjacent in G_{1+\varepsilon}(\widetilde{X}), and within error \eta_m of \mu and \nu. Hence the unit direction from \phi(\mu) to \phi(\nu) agrees with \nu - \mu to within O(\eta_m).
   Because x_0 is (K, \varepsilon)-good and \phi(\mu) is at graph distance \le m < K from 0, the site \phi(\mu) is \varepsilon-good. By Step 1, its six (1+\varepsilon)-neighbors lie within O(\varepsilon) of a unit regular hexagon centered at \phi(\mu) rotated to match the direction \phi(\nu) - \phi(\mu). Thus the neighbor p_\mu(\lambda) corresponding to \lambda - \mu satisfies
   
   
   for an absolute constant C_0 > 0.
 * Well-definedness (closing cycles): If \lambda receives candidate images p_{\mu_1}(\lambda) and p_{\mu_2}(\lambda) from two different parents \mu_1, \mu_2 \in \Lambda_m, then
   
   
   Choosing \varepsilon small enough that 2\eta_K < 1, the 1-separation of \widetilde{X} forces p_{\mu_1}(\lambda) = p_{\mu_2}(\lambda). Thus \phi(\lambda) is uniquely defined.
 * Injectivity: For any distinct \lambda_1, \lambda_2 \in \Lambda_K, \Vert{}\lambda_1 - \lambda_2\Vert{} \ge 1, so \Vert{}\phi(\lambda_1) - \phi(\lambda_2)\Vert{} \ge 1 - 2\eta_K > 0.
Choosing \varepsilon small enough that \eta_K = O(C_0^K \varepsilon) < \min(\eta, 1 - 1/\sqrt{3}) completes the induction. \square
Step 4: Excluding Extra Sites
Suppose there exists an extra site z \in \widetilde{X} \cap \overline{B(0, R)} that does not lie in \phi(\Lambda_K). Because the covering radius of the unit triangular lattice \Lambda is 1/\sqrt{3} and \Lambda_{K-1} covers \overline{B(0, R + 1/2)}, there exists a lattice point \lambda \in \Lambda_{K-1} such that \Vert{}z - \lambda\Vert{} \le 1/\sqrt{3}. By the triangle inequality,


contradicting the 1-separation of \widetilde{X}. Hence


so no extra sites can appear anywhere inside \overline{B(0, R)}.
Step 5: Boundary Points of the Disk \overline{B(0, R)}
 * For every \lambda \in \Lambda \cap \overline{B(0, R)}, its unique image \phi(\lambda) \in \widetilde{X} lies within distance \eta of \lambda (so it sits inside B(0, R + \eta)).
 * Conversely, every site z \in \widetilde{X} \cap \overline{B(0, R)} equals \phi(\lambda) for a unique \lambda \in \Lambda \cap B(0, R + \eta).
 * Generic radii: If \Lambda has no points on the circle \partial B(0, R) (i.e., R^2 is not of the form a^2 + ab + b^2 for a, b \in \mathbb{Z}), then \operatorname{dist}(\Lambda, \partial B(0, R)) =: \gamma_R > 0. Choosing \eta < \gamma_R guarantees that \phi maps \Lambda \cap \overline{B(0, R)} bijectively onto \widetilde{X} \cap \overline{B(0, R)}, with exact Hausdorff distance \le \eta.
 * Boundary-hitting radii: When R^2 = a^2 + ab + b^2, a lattice point \lambda on \partial B(0, R) can have its perturbed copy \phi(\lambda) fall inside \overline{B(0, R)} by O(\varepsilon) or outside by O(\varepsilon), so the finite set \widetilde{X} \cap \overline{B(0, R)} need not have the same cardinality as \Lambda \cap \overline{B(0, R)}, though the full neighborhood converges in the local-weak (vague) topology on \mathbb{R}^2 (and in Hausdorff distance on any slightly perturbed radius R' \in (R - \eta, R + \eta) avoiding lattice norms).

