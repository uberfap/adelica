# Spectral Tensor Geometry round 10: endpoint objection and a near-minimizer consequence

[Archived Gemini audit](gemini-round-10-reply.md) · [Sharp-limit proof](spectral-tensor-geometry-round-9-results.md) · [Compact theorem](spectral-tensor-geometry-round-8-results.md) · [Next audit prompt](gemini-round-11-prompt.md)

## The reported endpoint gap does not apply

Gemini verifies the nearest-neighbor band estimate, subsequence grouping, and dense-ball extraction. Its objection is correct **if** one tries to estimate the threshold shadow of a retained piece using the original witness segments. The sharp-limit proof makes no such inference.

There are three separate objects:

1. **The original placement \(X\).** At extraction only, every witness from a remainder anchor is a pair of sites in \(X\). Thus every line counted by the witness incidence lies in the original \(Cr\)-threshold shadow (up to null lines through sites). This is the only use of the witness endpoints.
2. **The extracted piece \(S_i\subset X\).** It consists only of assigned anchors. They are \(r_i\)-separated because each anchor's nearest distance to *all* sites of \(X\) is at least \(r_i\). Its containing radius is \(O(r_i\sqrt n)=O(r_i\sqrt{|S_i|})\), since each piece contains a fixed positive fraction of the sites for the fixed pruning tolerance. Scale by \(1/r_i\) and apply round 8 directly to \(S_i\). The theorem assumes bounded occupancy and a containing radius, not an upper bound on nearest-neighbor distances or an internal threshold-connected witness graph. It computes a lower bound for \(\kappa(S_i)\) from \(S_i\)'s **own** full layer cake, using its own pairs.
3. **The family of pieces.** The pieces are disjoint because each anchor is assigned once and no witness endpoints are adjoined. The overlap estimate uses their actual internal-cut line sets and the lower bounds \(r_i\) on their spacings. In fact the analytic inequality for inverse shortest crossing lengths holds even for overlapping sets; disjointness is needed here for counting retained sites, not for the pointwise maximum inequality.

The fixed comparability constant \(C\) is used only to set the extraction radius and the minimum mass of an extracted piece; it does not multiply the bound for \(\kappa(S_i)\). Hence there is no \(1/C\) loss from using a fixed-width scale band. The compact theorem is the substantive downstream input, so the next independent audit is directed there, especially at the conversion from positive pair density to positive line-slice mass. No change to the sharp-limit argument is required by this reply.

## Consequence: one piece contains almost all sites of a near-minimizer

**Proved as a compactness consequence, not disk-shape rigidity.** Suppose \(\kappa(X_n)/\sqrt n\to \sqrt{\pi\sqrt3/2}\). For each fixed pruning tolerance \(\epsilon>0\), the round 9 extraction works after passing from any subsequence to a further subsequence. Let \(q_i\) be the limits of the finitely many piece proportions \(|S_i|/n\), passing to a further subsequence if necessary. The two inequalities from that proof give \(\sum_i q_i\ge1-2\epsilon\) and \(\sum_i\sqrt{q_i}\le1\), the latter by near-optimality, the compact sharp theorem on each piece, and the vanishing overlap errors. Therefore
\[
1-2\epsilon\le \sum_iq_i\le\sqrt{\max_i q_i}\sum_i\sqrt{q_i}\le\sqrt{\max_i q_i}.
\]
Thus one compact piece contains at least \(((1-2\epsilon)^2-o(1))n\) sites. In that piece, after scaling by the reciprocal of its reference spacing, sites are unit-separated and lie in a disk of radius \(O_\epsilon(\sqrt n)\) along the extracted subsequence (the constant can also depend on the sequence). The reference scale may vary with \(n\), the discarded set may include outliers, and this does not assert that the entire configuration has bounded diameter in those units or that the empirical limit is a uniform disk.
