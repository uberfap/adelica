# Gemini round 11 reply

Archived as received; blank display equations are left as supplied. See the [independent response](spectral-tensor-geometry-round-11-results.md).

There is a genuine gap at the exact step you flagged: passing from positive 2D spatial density q_t(z) > 0 to positive 1D line-slice mass \int q_t(L_{\theta, s})\,d\tau > 0 in order to invoke Karasev–Petrunin–Plakhov (KPP).
1. What Does Follow from Strong L^2 Convergence
From strong L^2(\mu) convergence of the rescaled line-hit counts f_{t, R} \to f_t, where


lower semicontinuity of the support measure (via Fatou’s lemma along an a.e. convergent subsequence) gives only the essential mean-shadow lower bound:

Let E_t := \{z \in \mathbb{R}^2 : q_t(z) > 0\} and let


be the essential projection of E_t.
First, the direction factor \vert{}\langle v, u_\theta \rangle\vert{} is not a fatal obstruction: for each fixed z, \nu_z is a probability measure on directions and thus has at most countably many atoms, so \nu_z(\{\pm u_\theta^\perp\}) = 1 for at most countably many \theta \in [0, \pi). By Fubini on [0, \pi) \times E_t, for a.e. \theta the set of z \in E_t where \int \vert{}\langle v, u_\theta\rangle\vert{}\,d\nu_z(v) = 0 has 2D Lebesgue measure 0. Hence S_\theta = S_\theta^{\mathrm{ess}}(E_t) up to a 1D null set for a.e. \theta.
2. The Exact Gap (Raw Projection vs. Essential Projection)
You want to conclude


from the KPP mean-shadow inequality, which asserts


for every planar Borel set E, using the raw set-theoretic projection \pi_\theta(E).
Because S_\theta^{\mathrm{ess}}(E_t) \subseteq \pi_\theta(E_t), the inequality goes the wrong way to apply KPP directly to E_t:

Even if you replace E_t by a full-measure Borel subset \widetilde{E}_t \subseteq E_t (so \vert{}\widetilde{E}_t\vert{}_2 = \vert{}E_t\vert{}_2):
 * For any fixed \theta, the bad slice set B_\theta := \{s \in \pi_\theta(\widetilde{E}_t) : \vert{}\widetilde{E}_t \cap L_{\theta, s}\vert{}_1 = 0\} intersects \widetilde{E}_t in a set of 2D Lebesgue measure zero (by Fubini: \int_{B_\theta} \vert{}\widetilde{E}_t \cap L_{\theta, s}\vert{}_1\,ds = 0).
 * However, a 2D null set can have positive 1D projection in a given direction—indeed, in every direction (e.g., a curve or a 1-rectifiable set).
 * Therefore, removing \pi_\theta^{-1}(B_\theta) only works for one \theta (or countably many \theta); the uncountable union \bigcup_{\theta \in [0,\pi)} \bigl(\widetilde{E}_t \cap \pi_\theta^{-1}(B_\theta)\bigr) is not automatically 2D-null.
In short, the proof needs the unproved claim


which is strictly stronger than the raw-projection statement of KPP and is not justified by Fubini’s theorem or by deleting one 2D null set in advance.
3. How to Repair It (Without Changing KPP)
To close this gap strictly from the raw-projection form of KPP, you need to replace E_t by a set whose raw projections actually sit inside S_\theta^{\mathrm{ess}}(E_t)—for example, by approximating E_t from within by open sets or finite unions of small squares/disks (if q_t is lower semicontinuous, E_t = \{q_t > 0\} is open, and every line meeting an open set meets it in an open interval of strictly positive 1D length!).
If q_t is only an L^\infty density with no lower semicontinuity, you cannot take E_t open directly. Instead, for any \varepsilon > 0 and any measurable E_t \subset \mathbb{R}^2 of finite measure, let E_t^{(\delta)} = E_t + B(0, \delta)? That inflates the projection. Conversely, let E_t^{-\delta} be the set of points z where \vert{}E_t \cap B(z, \delta)\vert{}_2 > \frac{1}{2}\vert{}B(z, \delta)\vert{}_2: this is an open set with \vert{}E_t^{-\delta}\vert{}_2 \to \vert{}E_t\vert{}_2 as \delta \to 0^+, so KPP gives M(E_t^{-\delta}) \ge \sqrt{\pi\vert{}E_t^{-\delta}\vert{}_2} \to \sqrt{\pi\vert{}E_t\vert{}_2}, but a line through z \in E_t^{-\delta} still only hits E_t in positive 2D neighborhood measure, not guaranteed positive 1D slice measure unless you convolve q_t in space—which corresponds to thickening the line-hit count in s and proving an o(1) error bound on F_R(t) as the thickening \delta \to 0^+.
Verdict
 * Gap found: The step \mu(\{(\theta, s) : f_t(\theta, s) > 0\}) \ge \sqrt{\pi \vert{}\{q_t > 0\}\vert{}} conflates the essential projection S_\theta^{\mathrm{ess}}(E_t) (lines with positive 1D slice mass in E_t) with the raw projection \pi_\theta(E_t) used in KPP. For a general L^\infty density q_t, the direction factor \vert{}\langle v, u_\theta\rangle\vert{} is harmless, but replacing M^{\mathrm{ess}}(E_t) with M(E_t) fails without an extra regularity/approximation argument (such as proving M^{\mathrm{ess}}(E) \ge \sqrt{\pi \vert{}E\vert{}} directly for Borel sets via a density/covering approximation).

