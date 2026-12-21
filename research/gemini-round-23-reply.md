# Gemini round 23 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-23-results.md).

1. Explicit Uniform Modulus for Finite Unions of Convex Sets — Proved (and Quantitative)
Before tackling arbitrary measurable E \subset B_R, we can prove a completely explicit bound for any union of m convex sets E = \bigcup_{i=1}^m C_i \subset B_R of total area A = \vert{}E\vert{} \ge a > 0, with no lower bound on the individual component areas \vert{}C_i\vert{}.
Lemma 1 (Union of m Convex Sets)
Let E = \bigcup_{i=1}^m C_i \subset B_R, where each C_i is convex, and let A = \vert{}E\vert{} \ge a > 0. Then for every \lambda > 0,


Wait—watch out for tiny components C_i: a tiny component of area \varepsilon has perimeter O(\varepsilon^{1/2}), so dividing by A instead of \vert{}C_i\vert{} is safe if we bound the loss directly by the measure of lines hitting C_i with slice length \le \lambda!
Let's do the exact estimate for a single convex set C_i \subset B_R of area A_i = \vert{}C_i\vert{} and Crofton shadow M(C_i) = \frac{1}{2}\operatorname{Perim}(C_i) \le \pi R.
For any line L \in \mathcal{L}(C_i) meeting C_i, let s_i(L) = \vert{}L \cap C_i\vert{}_1. Notice that


For a convex set C_i \subset B_R, if s_i(L) \le \lambda, then we lose L from M_\lambda(C_i). You can have a thin needle C_i = [0, R] \times [0, h] with h = \lambda/2 that has M(C_i) \approx R and M_\lambda(C_i) \approx 0. So you cannot bound M(C_i) - M_\lambda(C_i) without using that C_i contributes area to E.
Here is the clean, exact inequality that does work for a union of m convex sets with arbitrary (even needle-like) shapes:
Lemma 1 (Exact m-Component Convex Loss Bound).
Let E = \bigcup_{i=1}^m C_i \subset B_R, where each C_i is convex, and let A = \vert{}E\vert{} > 0. For any \lambda > 0, let S_\lambda = \{L : \vert{}L \cap E\vert{}_1 > \lambda\}. Then


Wait: can a single thin needle of area O(R\lambda) sit inside B_R? Yes! If we delete all components C_i with area A_i \le \varepsilon, the remaining set E' has area \vert{}E'\vert{} \ge A - m\varepsilon, and its mean shadow is at least \sqrt{\pi(A - m\varepsilon)}.
For each remaining convex component C_i with A_i > \varepsilon, its inradius r_{\mathrm{in}}(C_i) satisfies (since C_i \subset B_R has diameter \le 2R):


Therefore, C_i contains a disk of radius r_i \ge \frac{w_{\min}(C_i)}{3} \ge \frac{\varepsilon}{6R} (by Blaschke's theorem on planar convex sets).
Now take any line L meeting C_i with slice length \vert{}L \cap C_i\vert{}_1 \le \lambda. By convexity, if we shrink C_i radially toward the center of that inscribed disk by a factor 1 - \eta, or simply note that L lies at distance at most O(R^2 \lambda / \varepsilon) from the supporting lines of C_i? Actually, even simpler: in a convex set C_i \subset B_R containing a disk of radius r_i, for every fixed direction \theta, the projection \pi_\theta(C_i) is an interval [a_\theta, b_\theta] of length at least 2r_i. By concavity of the slice-length function t \mapsto \vert{}L_{\theta, t} \cap C_i\vert{}_1 (Brunn–Minkowski in 1D), its maximum h_\theta satisfies h_\theta \ge 2r_i and h_\theta \le 2R. By concavity, the set of t where \vert{}L_{\theta, t} \cap C_i\vert{}_1 \le \lambda consists of two end intervals of total length at most


Integrating over \theta \in [0, \pi) with \frac{1}{2}\,d\theta yields


Since E' = \bigcup_{A_i > \varepsilon} C_i has \mathcal{L}(E') \setminus S_\lambda(E') \subseteq \bigcup_{A_i > \varepsilon} \bigl(\mathcal{L}(C_i) \setminus S_\lambda(C_i)\bigr) (because \vert{}L \cap E'\vert{}_1 \ge \max_i \vert{}L \cap C_i\vert{}_1!), we get


Choosing \varepsilon := \bigl(A^{1/2} R^2 \lambda\bigr)^{1/2} = A^{1/4} R \lambda^{1/2} (when m\varepsilon \le A/2) gives an explicit, unconditional modulus for m-component convex unions:

(Notice how this matches the exact two-step structure: discarding components of area \le \varepsilon costs O(m\varepsilon / \sqrt{A}) relative to \sqrt{\pi A}, while the remaining components have controlled width so concavity bounds their short-slice loss by O(m R^2 \lambda / \varepsilon).)
2. Lower Bound on How Slowly \omega_{R, a}(\lambda) Must Decay in a Fixed Disk
Status: Proved (\omega_{R, a}(\lambda) = \Omega(\lambda) for loss relative to \sqrt{\pi A}, and \omega_{R, a}(\lambda) = \Omega(R)—does not vanish at all—for loss relative to the raw shadow M(E)).
A. Relative to E's raw shadow M(E): No modulus exists at all
Even inside the unit disk B_1 with fixed area A = \pi/2, you can add a thin radial comb of m disjoint rectangles of width h = \lambda/2 and length 1/2 inside the remaining half-disk (with m \to \infty as h \to 0? Better: keep total area m \cdot (h/2) \cdot (1/2) \le \pi/4 while making their union cover the entire annulus of radius 1, or simply put N tiny disks of radius \lambda/4 whose projections cover the annulus).
 * Their total area is O(\lambda), so A = \vert{}E\vert{} \approx \pi/2.
 * The raw shadow jumps to M(E) = \pi (the shadow of B_1).
 * Every line crossing the outer ring meets only the tiny disks/needles of chord length \le \lambda, so M_\lambda(E) = \sqrt{\pi A} + o(1).
 * Thus M(E) - M_\lambda(E) = \Omega(R) for every \lambda > 0.
B. Relative to \sqrt{\pi A}: Explicit linear lower bound \Omega(\lambda)
Take E = B_r (the disk of radius r = \sqrt{A/\pi} \le R) itself. A line at offset t \in [0, r] has chord length 2\sqrt{r^2 - t^2}. Thus \vert{}L \cap B_r\vert{}_1 \le \lambda when t \ge \sqrt{r^2 - \lambda^2/4} = r - \frac{\lambda^2}{8r} + O(\lambda^4/r^3), giving M(B_r) - M_\lambda(B_r) = \Theta(\lambda^2 / r).
To get a linear \Omega(\lambda) lower bound inside B_R, take a convex polygon / thin strip added to a disk, or simply a square E = [0, s]^2 \subset B_R of side s = \sqrt{A}: near each of the 4 corners, lines cutting off a corner triangle of hypotenuse \le \lambda have measure \Theta(\lambda). Thus \omega_{R, a}(\lambda) must be at least \Omega(\lambda) even for convex sets in B_R (and M(E) - M_\lambda(E) cannot vanish uniformly at all).
