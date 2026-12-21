# Gemini round 15 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-15-results.md).

Status: Disproved for the root-aligned patch. The positional error bound obtained by tracking edge directions from the root cannot be improved to O(K\varepsilon): a smooth logarithmic spiral twist of the unit triangular lattice gives an explicit 1-separated packing where every vertex has exactly six (1+\varepsilon)-neighbors, yet the root-aligned patch has positional error \Omega(K\varepsilon \log K).
(Remark: This counterexample specifically rules out the O(K\varepsilon) bound for the root-aligned patch. If the global rotation Q \in SO(2) is instead chosen freely for the entire ball of radius K—for instance, matching the outer boundary angle \theta(K) rather than the root angle \theta(0)—the spiral twist itself drops back to O(K\varepsilon) error.)
Explicit Counterexample: Logarithmic Spiral Twist
Let \Lambda = \mathbb{Z} + \mathbb{Z}e^{i\pi/3} \subset \mathbb{C} be the unit triangular lattice, and fix 0 < \varepsilon \le 0.1. Define f : \mathbb{C} \to \mathbb{C} by


and set X := f(\Lambda) with root x_0 := f(0) = 0.
Proof of All Properties
1. Global derivative bounds
In polar coordinates z = r e^{i\varphi}, we have f(z) = \left(1 + \frac{\varepsilon}{2}\right) r e^{i(\varphi + \theta(r))}. Computing the derivatives along the orthonormal frame (\hat{e}_r, \hat{e}_\varphi) gives


where


For any unit vector v = v_r \hat{e}_r + v_\varphi \hat{e}_\varphi \in S^1,


Using \vert{}2v_r v_\varphi\vert{} \le 1, 0 \le v_r^2 \le 1, and \vert{}t(r)\vert{} \le \varepsilon/5:
 * Lower bound: For 0 < \varepsilon \le 0.1,
   
 * Upper bound: For 0 < \varepsilon \le 0.1,
   
Thus every singular value of Df(z) lies in \bigl(1 + \frac{\varepsilon}{4},\; 1 + \varepsilon\bigr) globally on \mathbb{C} (smoothly extending to z = 0, where Df(0) = \left(1 + \frac{\varepsilon}{2}\right) I).
2. Global 1-separation and exact degree 6
The map f is a smooth bijection \mathbb{C} \to \mathbb{C} with explicit inverse


Hence every singular value of D(f^{-1}) is strictly less than \bigl(1 + \frac{\varepsilon}{4}\bigr)^{-1} everywhere on \mathbb{C}. Applying the mean value inequality along straight segments in \mathbb{C} to both f^{-1} and f yields, for all z, w \in \mathbb{C},


Therefore, in X = f(\Lambda):
 * 1-separated: Every distinct pair z, w \in \Lambda has \Vert{}z - w\Vert{} \ge 1, so \Vert{}f(z) - f(w)\Vert{} \ge 1 + \frac{\varepsilon}{4} > 1.
 * Six (1+\varepsilon)-neighbors at every vertex: Every adjacent pair in \Lambda (\Vert{}z - w\Vert{} = 1) satisfies \Vert{}f(z) - f(w)\Vert{} \le 1 + \varepsilon, while every non-adjacent pair (\Vert{}z - w\Vert{} \ge \sqrt{3}) satisfies \Vert{}f(z) - f(w)\Vert{} \ge \sqrt{3} > 1 + \varepsilon (as \varepsilon \le 0.1).
3. Lower bound \Omega(K\varepsilon \log K) on the root-aligned error
Align the packing around x_0 = f(0) = 0 by rotating so that the root edge f(1) - f(0) lies on the positive real axis, giving \widetilde{f}(z) := e^{-i\theta(1)} f(z) with \theta(1) = -\frac{\varepsilon}{10}\ln 2.
At the lattice point z = K \in \Lambda_K,


Since K^2\varepsilon is small, the angle u_K := \frac{\varepsilon}{10}\ln\!\bigl(\frac{K^2+1}{2}\bigr) lies in (0, \pi/2), so \sin u_K \ge \frac{2}{\pi} u_K. Hence

(Rotating instead to align with any other edge incident to x_0 changes the reference angle only by O(\varepsilon), leaving the \Omega(K\varepsilon\log K) lower bound intact.)

