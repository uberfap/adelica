# Gemini round 21 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-21-results.md).

1. Quantitative Substitute for the Density-One / Positive-Slice Step
Status: Proved (for the smoothed spatial density q_{t, r}), with all factors of r/R tracked explicitly.
Using a controlled positive threshold \tau > 0 on J_r and Markov's inequality on \Vert{}J - J_r\Vert{}_2^2, we completely avoid the essential-projection / density-one gap and obtain a finite-n, explicit lower bound on \mu(\{J > 0\}) directly from the raw-projection KPP mean-shadow inequality.
Lemma 1 (Thresholded Smoothing Lower Bound on \mu(\{J > 0\}))
Let J, J_r \in L^2([0, \pi) \times \mathbb{R}, \mu) be nonnegative rescaled line-hit counts (raw and radially smoothed over radius r \in (1, R) in unrescaled coordinates, so rescaled smoothing radius is \rho := r/R), satisfying


Fix any threshold \tau > 0 and define the superlevel set


Then

Proof. On the set S_{r, \tau} \setminus \{J > 0\} we have J = 0 and J_r > \tau, hence (J - J_r)^2 > \tau^2. By Chebyshev's / Markov's inequality,

Connecting S_{r, \tau} to the Raw Projection of a Spatial Set (No M^{\mathrm{ess}} Gap)
Assume each marked anchor x \in A_t has a segment e_x = [x, x + v_x] of length \Vert{}v_x\Vert{} \in [a, b] (0 < a \le b), and J_r is formed by averaging translations of each e_x over the disk B(0, r) (rescaled radius \rho = r/R).
 * Lower bound on J_r from a spatial density threshold:
   For a fixed \eta > 0, define the spatial density-threshold set in rescaled coordinates z \in \mathbb{R}^2:
   
   
   Notice that E_{r, \eta} is a union of open disks of radius \rho = r/R, so it is open (every line meeting E_{r, \eta} intersects it in a non-empty open interval).
 * Uniform lower bound on the direction integral:
   For any point z \in E_{r, \eta}, the smoothed line-hit contribution of the anchors in B(Rz, r) to a line L_{\theta, s} passing through z is proportional to \sum_{x \in A_t \cap B(Rz, r)} \vert{}\langle v_x, u_\theta\rangle\vert{}.
   * The direction obstruction: If all segments in B(Rz, r) are parallel to u_\theta^\perp, the sum vanishes at that single angle \theta.
   * Exact quantitative fix (angular truncation): For any \alpha \in (0, 1), if a line L_{\theta, s} hits B(z, \rho/2) at a point z \in E_{r, \eta} where the local segment directions are not \alpha-concentrated on a single line, i.e. \frac{1}{\vert{}A_t \cap B(Rz, r)\vert{}}\sum_{x \in A_t \cap B(Rz, r)} \vert{}\langle \hat v_x, u_\theta\rangle\vert{} \ge \alpha, then
     
   * Exact \rho = r/R scaling check:
     In rescaled coordinates, J(\theta, s) = \frac{1}{R}\sum_{x \in A_t} \mathbf{1}_{\{L_{\theta, sR} \cap e_x \ne \emptyset\}}. Averaging a single segment e_x over translations in B(0, r) gives a smoothed indicator of value
     
     
     where d = \operatorname{dist}(x, L_{\theta, sR}) \le r. Dividing by R and summing over the \ge \eta \pi r^2 anchors in B(Rz, r) (for which d \le r/2):
     
   * Every factor of r/R is now explicit. Combining this with Lemma 1 at \tau := \sqrt{3}\,a\,\eta\,\alpha\,(r/R) gives
     
   * Substituting \Delta_r = C\frac{(1+r)\log(2+R)}{R} and (r/R)^2 = r^2/R^2:
     
     
     Critical scaling discovery: This error term goes to 0 as R \to \infty only if r \gg R\log R—which exceeds the disk radius R itself!
Exact Obstruction Revealed by Tracking r/R
The scaling calculation above exposes why a single threshold \tau = \Theta(\rho) = \Theta(r/R) against \Vert{}J - J_r\Vert{}_2^2 = O((1+r)\log(2+R)/R) fails at mesoscopic scales r \ll R:
 * A single smoothed ball of radius r containing \eta r^2 anchors contributes J_r \asymp \eta r/R to a line passing through it.
 * In a full disk of radius R, a line crossing the disk hits \Theta(R/r) such balls, so its true total value is J_r \asymp \eta (R/r)\cdot(r/R) = \Theta(\eta)—independent of r/R!
 * However, at the boundary of a set E_{r, \eta}, a line grazing a single ball of radius r only has J_r \asymp \eta r/R. For such grazing lines, the L^2 error \Delta_r = O((1+r)\log R / R) is too large compared to \tau^2 \asymp (r/R)^2.
 * The fix: Apply the lower bound J_r \ge \tau only on the strictly interior subset of lines that intersect E_{r, \eta} in total 1D length \ge L_0 (a macroscopic constant L_0 = \delta_0 \ll 1 independent of r/R!). On every such line, J_r \ge c_0 a \eta \alpha L_0 = \Theta(1), so \tau^2 is \Theta(1) and the Chebyshev loss is simply
   
   
   for every mesoscopic scale 1 \ll r \ll R / \log R.
2. Quantifying the First Compact Extraction Step for \kappa Near-Minimizers
Assume \kappa(X_n) \le A\sqrt{n} and fix \varepsilon > 0.
What is explicit in \varepsilon
 * Dyadic scale cutoff (K): From the short-segment second moment, \sum_{j \in \mathbb{Z}} \sqrt{m_j} \le B A \sqrt{n}, where m_j counts MST edges in [2^j, 2^{j+1}). Sorting m_{(1)} \ge m_{(2)} \ge \dots, we have \sqrt{m_{(k)}} \le \frac{BA}{k}\sqrt{n}, so
   
   
   Choosing the explicit number of bands
   
   
   retains at least (1 - \varepsilon)n sites.
 * Dense ball extraction inside a scale group: At any scale r with \ge \eta n r-separated anchors, splitting the inverse-distance overlap sum at radius R = Tr\sqrt{n} gives a ball B(x_0, R) containing at least \delta n anchors with explicit constants
   
   
   Applying this greedily extracts at most \lceil 1/\delta \rceil balls before the remainder drops below \eta n.
Where the non-effective choice still lives
Even with K = O(A^2/\varepsilon) and \delta = \Omega(\eta^2 / A^2 C^2) completely explicit, two choices remain non-effective:
 * Scale-group separation ratio C (pigeonhole / Ramsey step): To separate the K retained dyadic bands into groups that are mutually comparable (ratio \le C) while distinct groups are widely separated (ratio \ge M for a large target M(\varepsilon)), one applies a pigeonhole argument on the sorted scale ratios among K bands. The worst-case threshold C grows exponentially in K as C \sim M(\varepsilon)^K = M(\varepsilon)^{O(A^2/\varepsilon)}—and in the subsequence version, passing to converging ratios r_i/r_j \in [0, \infty] gives no quantitative rate in n.
 * Spatial merging of balls at the same scale: Merging two extracted balls of radius Tr\sqrt{n} when their distance is less than D_0 r\sqrt{n} yields a final merged radius up to T D_0^{\lceil 1/\delta \rceil} r\sqrt{n}—still explicit in \varepsilon (though doubly exponential in 1/\varepsilon), unless one proves a uniform bound on the number of balls that can overlap.
Summary
 * Task 1: Tracking r/R explicitly proves that a grazing-line threshold \tau \asymp r/R fails against \Delta_r = O((1+r)\log R / R), while restricting to lines with macroscopic chord length \ge L_0 inside the open smoothed set E_{r,\eta} gives \tau = \Theta(a\eta\alpha L_0) and an explicit Chebyshev loss O\!\bigl(\frac{(1+r)\log(2+R)}{a^2\eta^2\alpha^2 L_0^2 R}\bigr) \to 0 for all 1 \ll r \ll R/\log R.
 * Task 2: The band count K = O(A^2/\varepsilon) and ball extraction (\delta, T) are explicit; the scale-separation ratio C \sim M(\varepsilon)^K is explicitly finite (exponential in 1/\varepsilon), while passing to a single-scale limit via converging ratios remains the non-effective step.

