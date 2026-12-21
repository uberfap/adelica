# Gemini round 22 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-22-results.md).

1. Uniform \sqrt{\pi\vert{}E\vert{}} - \omega(\lambda) Bound — Disproved without a Diameter/Perimeter Bound
For any fixed a > 0 and any fixed \lambda > 0, no uniform modulus \omega(\lambda) \to 0 exists over all bounded measurable (even convex) sets E \subset \mathbb{R}^2 with \vert{}E\vert{} = a: the Crofton mass of lines with E-slice length greater than \lambda can be driven all the way to 0 while \vert{}E\vert{} = a remains fixed.
Counterexample (Thin Rectangle)
Fix a > 0 and \lambda > 0. For L > a/\lambda, set h := a/L < \lambda and let


so E_L is a bounded convex set of area \vert{}E_L\vert{} = a.
Consider any line L_{\theta, t} making angle \alpha \in [0, \pi/2] with the horizontal axis (the long edge of E_L).
 * If \alpha > 0, the intersection E_L \cap L_{\theta, t} is a segment whose vertical projection has length at most h, so its length is at most h / \sin\alpha.
 * Thus \vert{}E_L \cap L_{\theta, t}\vert{}_1 > \lambda implies \sin\alpha < h/\lambda, i.e., \alpha \in [0, \alpha_0) where \alpha_0 := \arcsin(h/\lambda) \in (0, \pi/2).
For a fixed angle \alpha, the set of offsets t for which L_{\theta, t} meets E_L is an interval of length


Because there are two symmetric angle intervals of length \alpha_0 in \theta \in [0, \pi), integrating with respect to d\mu = \frac{1}{2}\,d\theta\,dt gives


Using 1 - \cos\alpha_0 = \frac{\sin^2\alpha_0}{1 + \cos\alpha_0} \le \sin^2\alpha_0 = h^2/\lambda^2 and h = a/L:

Hence, for every fixed \lambda > 0,


ruling out \sqrt{\pi\vert{}E\vert{}} - \omega(\lambda) unless \omega is allowed to depend on a diameter or perimeter bound (such as E \subseteq D_R). \square
(Remark: In the \kappa application, the rescaled compact pieces already lie in a fixed disk D_R of radius R = O(1), so E_L with L \to \infty is excluded. However, any quantitative proof for E \subseteq D_R must use R explicitly—and cannot come purely from a lower bound on \vert{}E\vert{} alone.)
2. Direction-Weighted Line Integral — Quantitative Angular Exceptional Set
For the direction-weighted integral


where \nu_z is an arbitrary probability measure on unit directions v \in S^1 (so 0 \le w(z, \theta) \le 1):
The same thin-rectangle counterexample shows that no uniform bound \mu(\{f > \tau\}) \ge \sqrt{\pi\vert{}E\vert{}} - \omega(\tau) holds without a diameter/perimeter bound (since f(\theta, t) \le \vert{}E \cap L_{\theta, t}\vert{}_1).
When you also want to pass from a slice-length bound \vert{}E \cap L_{\theta, t}\vert{}_1 > \lambda to a positive threshold f(\theta, t) > \tau, arbitrary direction marks \nu_z can concentrate on a single direction \pm u_\theta^\perp on a fixed line L_{\theta, t}. The quantitative angular exceptional set for a single point z is controlled directly by Markov's inequality:
Lemma. For any probability measure \nu on S^1 and any \alpha \in (0, 1), let


Then the Lebesgue measure of B_\alpha(\nu) satisfies


Actually, for every fixed v \in S^1, \vert{}\{ \theta \in [0, \pi) : \vert{}\langle v, u_\theta\rangle\vert{} < \beta \}\vert{} = 2\arcsin\beta \le \pi\beta. By Markov/Fubini on [0, \pi) \times S^1:
For a fixed line L_{\theta, t} with slice length \vert{}E \cap L_{\theta, t}\vert{}_1 > \lambda, the integral f(\theta, t) is small (f(\theta, t) < \alpha\lambda) only if at least half of the slice length consists of points z with w(z, \theta) < 2\alpha. Integrating over \theta \in [0, \pi):


Since \int_0^\pi \vert{}\langle v, u_\theta\rangle\vert{}\,d\theta = 2 for every v \in S^1, we have \int_0^\pi w(z, \theta)\,d\theta = 2 identically. For a single measure \nu_z, a small value of w(z, \theta) requires \nu_z to concentrate near \pm u_\theta^\perp. Even better, if \nu_z = \delta_{v(z)} is a single direction, then \vert{}B_{2\alpha}(\delta_{v(z)})\vert{}_1 = 2\arcsin(2\alpha) \le 2\pi\alpha. In general, for an arbitrary probability measure \nu_z, the exact worst-case bound is obtained by splitting \nu_z on \{\vert{}\langle v, u_\theta\rangle\vert{} \ge 4\alpha\}:


Applying Markov's inequality in \theta gives

Thus, without any regularity assumption on the direction marks \nu_z, the set of bad pairs (\theta, z) \in [0, \pi) \times E where w(z, \theta) < 2\alpha has product measure at most 8\pi\alpha \vert{}E\vert{}. By Fubini, for any fixed E \subseteq D_R, the Crofton measure of lines L_{\theta, t} that have \vert{}E \cap L_{\theta, t}\vert{}_1 > \lambda yet fail f(\theta, t) \ge \alpha\lambda satisfies

This quantitatively reduces the direction-weighted threshold problem to the unweighted slice-length problem (with explicit error 8\pi\alpha \vert{}E\vert{}/\lambda): choosing \alpha \ll \lambda / \vert{}E\vert{} makes the angular exceptional set arbitrarily small independently of the direction field \nu_z.

