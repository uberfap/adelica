# Gemini round 13 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-13-results.md).

Status: Proved. For every fixed \varepsilon > 0, all but o(n) sites of X_n must have a neighbor within distance 1 + \varepsilon. The proof gives an explicit linear density penalty for every site lacking such a neighbor.
Setup
Set r := \frac{1}{\sqrt{3}}. For each site x \in X_n, let V(x) be its Voronoi cell with respect to X_n, and define the truncated Voronoi cell


The sets W(x) are pairwise disjoint (up to boundary measure zero) and all lie inside the disk D(0, R_n + r).
Without loss of generality, shrink \varepsilon so that 0 < \varepsilon \le \frac{2}{\sqrt{3}} - 1 (proving the statement for smaller \varepsilon implies it for all larger \varepsilon). Let B_\varepsilon \subseteq X_n be the set of sites with no neighbor in X_n \setminus \{x\} at distance \le 1 + \varepsilon.
Lemma 1 (Disjointness of Chord Caps)
For any three distinct sites x, y, z \in X_n, the perpendicular bisectors \ell_{xy} and \ell_{xz} cannot intersect inside the open disk B(x, r).
Proof. Any intersection point q \in \ell_{xy} \cap \ell_{xz} is equidistant from x, y, z, so \Vert{}x - q\Vert{} is the circumradius R of \triangle xyz. (If x, y, z are collinear, \ell_{xy} and \ell_{xz} are parallel and do not intersect.) Because X_n is 1-separated, all three side lengths of \triangle xyz are at least 1. Let C \le \pi/3 be its smallest angle and c \ge 1 the opposite side. By the Law of Sines,

Consequently, for each x \in X_n, the truncated cell W(x) is obtained from the disk B(x, r) (of area \pi r^2 = \pi/3) by removing the pairwise disjoint open circular segments cut off by the bisectors \ell_{xy} of neighbors y with d_{xy} := \Vert{}x - y\Vert{} \in [1, 2r).
Lemma 2 (Per-Cell Area Lower Bound and \varepsilon-Penalty)
For each neighbor y_j of x with d_j = \Vert{}x - y_j\Vert{} \in [1, 2r), the bisector \ell_{xy_j} lies at perpendicular distance h_j = d_j / 2 \in \bigl[\frac{1}{2}, \frac{1}{\sqrt{3}}\bigr) from x, subtending a chord of central angle 2\theta_j where


The area of the removed circular segment is


Because the circular segments are pairwise disjoint inside B(x, r), the angles 2\theta_j are disjoint in [0, 2\pi), so \sum_j 2\theta_j \le 2\pi. Writing the remaining arc angle as \Phi := 2\pi - \sum_j 2\theta_j \ge 0, we obtain the exact identity


where


Observe the three elementary properties of \psi:
 * \psi is strictly decreasing on (0, \pi/6] (since \frac{\sin u}{u} is strictly decreasing on (0, \pi/3]).
 * \psi(\pi/6) = \frac{\sqrt{3}/2}{2\pi} - \frac{\sqrt{3}}{4\pi} = 0, so \psi(\theta) \ge 0 for all \theta \in (0, \pi/6].
 * \lim_{\theta \to 0^+} \psi(\theta) = \frac{1}{6} - \frac{\sqrt{3}}{4\pi} > 0, matching the coefficient of \Phi.
Therefore:
 * For every site x \in X_n:
   
 * For every site x \in B_\varepsilon: Every neighbor satisfies d_j > 1 + \varepsilon, hence \theta_j < \theta_\varepsilon := \arccos\!\bigl(\frac{\sqrt{3}}{2}(1 + \varepsilon)\bigr) < \frac{\pi}{6}. Setting
   
   
   monotonicity of \psi gives \psi(\theta_j) \ge c(\varepsilon) for every j and \frac{1}{6} - \frac{\sqrt{3}}{4\pi} > c(\varepsilon) for the arc term. Summing over \Phi + \sum_j 2\theta_j = 2\pi yields the explicit area penalty
   
Proof of the Main Result
Summing \vert{}W(x)\vert{} over all x \in X_n and using disjointness inside D(0, R_n + r):


Dividing both sides by \pi R_n^2:


Taking \limsup_{n\to\infty} with R_n \to \infty and \frac{n}{\pi R_n^2} \to \frac{2}{\sqrt{3}} gives


Since c(\varepsilon) > 0, it follows that


i.e., all but o(n) sites have a neighbor within distance 1 + \varepsilon. \square
(Remark: In fact, the same identity proves a stronger microscopic rigidity immediately—for any fixed \varepsilon > 0, all but o(n) sites have six neighbors within distance 1 + \varepsilon, because any site with \le 5 neighbors in (0, 2r) has \Phi \ge 2\pi - 5\cdot\frac{\pi}{3} = \frac{\pi}{3}, forcing \vert{}W(x)\vert{} - \frac{\sqrt{3}}{2} \ge \frac{\pi}{3}\bigl(\frac{1}{6} - \frac{\sqrt{3}}{4\pi}\bigr) > 0.)

