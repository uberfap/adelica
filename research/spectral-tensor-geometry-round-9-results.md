# Spectral Tensor Geometry round 9: sharp planar asymptotic minimum

[Archived Gemini reply](gemini-round-9-reply.md) · [Round 8 compact sharp bound](spectral-tensor-geometry-round-8-results.md) · [Independent audit prompt](gemini-round-10-prompt.md)

**Result.** Subject to the previously proved bounded-occupancy compact theorem (round 8), the proof below establishes the unrestricted sharp limit
\[
\lim_{n\to\infty}\frac{\kappa_n^{\min}}{\sqrt n}=\sqrt{\frac{\pi\sqrt3}{2}}.
\]
There is no minimum-spacing, aspect-ratio, or occupancy hypothesis on the original placements. The proof does not establish a finite-\(n\) sharp inequality or assert novelty. Its inputs include [the mean-shadow theorem](https://arxiv.org/abs/2606.10608) and [Oler's packing inequality](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/745BF5B96E3285103D53BCCE5D5B08AD/S000843950005428Xa.pdf) through round 8.

## 1. Overlap audit

For disjoint pieces \(X_i\), write \(f_i(L)=1/d_{X_i}(L)\), with value zero on trivial cuts, and let \(s_i>0\) be *any lower bound* on their minimum spacing. Then \(f_X\ge\max_i f_i\). For any finite family of nonnegative numbers, \(\sum_i f_i-\max_i f_i\le\sum_{i<j}\min(f_i,f_j)\) (just pair the maximum with each other term). Thus
\[
\kappa(X)\ge\sum_i\kappa(X_i)-\sum_{i<j}\frac{\mu(\mathcal L_i\cap\mathcal L_j)}{\max(s_i,s_j)} .
\]
This holds also when the pieces omit some sites of \(X\). Gemini's two overlap bounds are valid:
\[
\mu(\mathcal L_i\cap\mathcal L_j)\le\min(h_i,h_j),\qquad
\mu(\mathcal L_i\cap\mathcal L_j)\le
\pi\min(r_i,r_j)(r_i+r_j)/D
\]
for containing disks of radii \(r_i,r_j\) with center distance \(D>r_i+r_j\). The latter uses the allowable angular band and the shorter interval of offsets. Widely separated microscopic scales give a lower bound, not an upper bound: cross-pairs may add new contributions. For two far-apart pieces the reverse estimate \(\kappa(X_1\cup X_2)\le\kappa(X_1)+\kappa(X_2)+h(X_1\cup X_2)/(D-r_1-r_2)\) follows by bounding the inverse cross-pair length, and the extra term is \(O(1)\) when \(D/(r_1+r_2)\to\infty\).

## 2. Most sites occupy finitely many nearest-neighbor bands

Work on a sequence of placements of \(n\to\infty\) distinct sites with \(\kappa(X)\le B\sqrt n\) for a fixed \(B\). Any sequence relevant to a finite lower liminf has such a subsequence. For each dyadic length \(r_j=2^j\), let \(m_j\) count sites whose nearest-neighbor distance in the **original placement** belongs to \([r_j,2r_j)\).

Choose at every such site one segment to a nearest neighbor. The bases in band \(j\) are \(r_j\)-separated, whether or not the other endpoints belong to the band. The first incidence moment is at least \(r_jm_j\). The Crofton two-segment overlap bound \(O(r_j^2/D)\) and planar packing give second moment \(O(r_jm_j^{3/2})\); this is exactly the separated-segment estimate of round 3, with no spanning tree needed. Thus \(F_X(2r_j)\ge c r_j\sqrt{m_j}\), and integrating on disjoint intervals \([2r_j,4r_j)\) gives \(\sum_j\sqrt{m_j}\le C_0 B\sqrt n\).

Write the proportions \(m_j/n\) in descending order as \(p_1,p_2,\ldots\). Since \(\sum_i\sqrt{p_i}\le C_0 B\), we have \(p_i\le (C_0 B/i)^2\); the mass outside the \(K\) largest bands is at most \((C_0 B)^2/K\). For arbitrary \(\varepsilon>0\) fix \(K\) so this is at most \(\varepsilon\), keeping at most \(K\) bands. Pass to a subsequence on which the ratios between the chosen band scales have limits in \([0,\infty]\) (pad empty bands, or first fix the number of bands on a subsequence). Group bands whose ratios have positive finite limits. This is an equivalence relation, and there are at most \(K\) groups. In each group choose the smallest band scale \(r\); on the subsequence all its anchors have nearest-neighbor distance in \([r,Cr]\) for a fixed finite \(C\) for that group, so the anchors are \(r\)-separated. Ratios between representative scales of distinct groups tend to zero or infinity.

## 3. A scale group decomposes into finitely many compact pieces

Fix one group and let \(A\) be any remainder of \(m\ge\eta n\) of its anchors, for a fixed \(\eta>0\). Retain the original nearest-neighbor segment for each anchor as an incidence witness, even if its other endpoint is not in \(A\). Let \(M_T\) be the largest number of remainder anchors in a disk of radius \(Tr\sqrt n\) centered at an anchor of \(A\). For each anchor the sum of inverse distances to other bases within this radius is \(O(\sqrt{M_T}/r)\) by planar packing of \(r\)-separated bases. The sum to more distant bases is at most \(n/(Tr\sqrt n)=\sqrt n/(Tr)\). Since the witness lengths are between \(r\) and \(Cr\), the overlap estimate with constants depending on \(C\) gives
\[
\int N^2\,d\mu\le C_1 r m(1+\sqrt{M_T}+\sqrt n/T),
\qquad \int N\,d\mu\ge rm .
\]
All hit lines are in the \(Cr\)-threshold shadow of the **original** placement. Cauchy–Schwarz and \(F_X(Cr)\le Cr\,\kappa(X)\le Cr B\sqrt n\) imply
\[
1+\sqrt{M_T}+\sqrt n/T\ge \frac{\eta\sqrt n}{C_1 C B}.
\]
Take \(T>4C_1 C B/\eta\); for large \(n\) this forces \(M_T\ge\delta n\) for a fixed \(\delta>0\). Extract all remainder anchors in one such disk, remove them from the remainder, and repeat until fewer than \(\eta n\) anchors remain. Because each extraction contains \(\delta n\) sites, there are uniformly finitely many steps. The removed sites, not their witness endpoints, are the extracted pieces. Witnesses are used only for the original shadow bound above, so no closure under nearest neighbors is needed.

Apply this to each group with \(\eta=\varepsilon/K\). The discarded remainders total at most \(\varepsilon n\). Pass to a further subsequence with a fixed number of extracted balls for each group and limits of each pairwise center distance divided by \(r\sqrt n\) in \([0,\infty]\). Within a group, merge pieces whose centers have bounded rescaled distance. Boundedness is transitive by the triangle inequality, and all finitely many merged unions fit in disks of radius \(O(r\sqrt n)\). Distinct merged pieces in the same group have center distance \(\gg r\sqrt n\). Every piece still has at least a fixed positive fraction of \(n\) sites, and the pieces together retain at least \((1-2\varepsilon)n\).

## 4. Apply the compact theorem and combine

For each merged piece \(X_i\) of \(n_i\) sites in a scale group \(r_i\), divide coordinates by \(r_i\). Its sites are now unit-separated and lie in a disk of radius \(O(\sqrt n)=O(\sqrt{n_i})\). Thus round 8 gives \(\kappa(X_i)\ge(\sqrt{\pi\sqrt3/2}-o(1))\sqrt{n_i}\). The rescaling does not change \(\kappa\).

Write \(r_i\) as the spacing **lower bound** in §1. Pieces in different groups have scales with vanishing ratio; using \(\min(h_i,h_j)\), the overlap loss is at most \(O(\sqrt n\,\min(r_i,r_j)/\max(r_i,r_j))=o(\sqrt n)\). Pieces in the same group have containing disk radii \(O(r_i\sqrt n)\) and center distances \(\gg r_i\sqrt n\); the spatial overlap estimate again gives \(o(\sqrt n)\) loss. The number of pieces is fixed independently of \(n\) for each \(\varepsilon\). Consequently
\[
\liminf\frac{\kappa(X)}{\sqrt n}\ge
\sqrt{\frac{\pi\sqrt3}{2}}\sqrt{1-2\varepsilon}.
\]
All subsequences may be taken from one realizing the original liminf. Only after establishing the estimate for fixed \(\varepsilon\) do we let \(\varepsilon\downarrow0\). This proves the unrestricted lower bound. Near-minimizers for the infimum can be chosen with additive error \(1/n\), so attainment is not required.

For the matching upper bound, take the \(n\) nearest sites to the origin in the unit triangular lattice, resolving any outermost ties arbitrarily. Every nonzero lattice site has a unit neighbor strictly closer to the origin (choose one of six unit directions within \(30^\circ\) of the radial direction toward the origin). Thus the unit-edge graph is connected, and \(\kappa\) is just its hull half-perimeter. The containing disk has radius \((\sqrt{\sqrt3/(2\pi)}+o(1))\sqrt n\) by lattice counting. This gives the matching limsup for every \(n\). ∎
