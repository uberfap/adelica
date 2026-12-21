# Spectral Tensor Geometry round 11: essential shadow and an equality consequence

[Archived Gemini audit](gemini-round-11-reply.md) · [Round 6 density-point argument](spectral-tensor-geometry-round-6-results.md) · [Compact theorem](spectral-tensor-geometry-round-8-results.md) · [Next prompt](gemini-round-12-prompt.md)

## Raw and essential projections: the distinction is real, but already accounted for

The reply correctly notes that a null planar subset can have positive projection length. The proof does not remove a direction-dependent exceptional planar set and does not apply the mean-shadow theorem to the raw set \(\{q>0\}\). It applies the theorem to a single direction-independent representative: the planar density-one set. Here are the details.

Let \(E\subset\mathbb R^2\) be bounded measurable, and let \(E^1\) consist of its planar density-one points. It is Borel after choosing a measurable representative (the centered ball density is a function of the \(L^1\) class) and has area \(|E|\). For a fixed \(\theta\), put \(Z_\theta=\{t:\mathcal H^1(E\cap L_{\theta,t})=0\}\). In this argument one may assume \(E\) Borel, as for the densities in the compact proof, so the slice is measurable. Fubini gives \(|E\cap\pi_\theta^{-1}(Z_\theta)|=0\). If \(t\) is a density-one point of \(Z_\theta\) and \(\pi_\theta(x)=t\), then
\[
|B(x,r)\setminus\pi_\theta^{-1}(Z_\theta)|
\le 2r\,|(t-r,t+r)\setminus Z_\theta|=o(r^2).
\]
Thus \(x\) cannot also be a density-one point of \(E\): the sets \(E\) and \(\pi_\theta^{-1}(Z_\theta)\) have zero-area intersection, but two sets both of density one at \(x\) would have intersection of density one there. Therefore
\[
\pi_\theta(E^1)\cap Z_\theta\subseteq Z_\theta\setminus Z_\theta^1
\]
is null for each fixed \(\theta\). No union across directions is used. Conversely \(E^1\triangle E\) is null in the plane, so by Fubini their positive-length slices agree up to a null set of offsets for each fixed direction. Every positive-length slice of \(E^1\) meets \(E^1\). Consequently its raw projection and the essential projection of \(E\) agree up to an offset null set for each fixed direction. In particular
\[
M_{\mathrm{ess}}(E)=M(E^1)\ge\sqrt{\pi|E|}.
\]
The last step is precisely the Borel version of [Karasev–Petrunin–Plakhov](https://arxiv.org/abs/2606.10608), not a stronger assumption about raw projections.

In the compact proof, use \(E=\{q_t>0\}\). A nonnegative density has positive line integral exactly when its positive set has positive slice measure, for almost every offset. The direction-specific mark factor is positive for almost every joint \((x,\theta)\) for nonzero marks, and Fubini then applies to their slices. Thus the support of the limiting line-hit count has Crofton mass at least \(M(E^1)\), which gives the lower bound used in round 8. This proof worked already in round 6; the audit does not require smoothing or a change to the sharp-limit argument.

## Compact equality consequence: uniform density on a mean-shadow extremizer

Consider an asymptotically sharp sequence in the **separated compact regime** of round 8, normalized as there, and take any subsequence with the extracted site density \(\rho\) and pair densities. Write \(a(x)\) for the limiting effective threshold, \(g=1/a\), and \(\chi_t=\mathbf1_{\{a<t\}}\). Then \(g=\int_0^\infty\chi_t\,dt/t^2\), \(\int\rho=1\), and \(\rho\le 2g^2/\sqrt3\). Equality at the two ends of the proved chain
\[
\liminf\kappa/\sqrt n\ \ge\
\sqrt\pi\int_0^\infty\|\chi_t\|_2\,dt/t^2
\ \ge\ \sqrt\pi\|g\|_2\ \ge\ \sqrt{\pi\sqrt3/2}
\]
forces equality at every step. Thus \(\rho=2g^2/\sqrt3\) almost everywhere. Equality in the integral triangle inequality follows by taking the inner product with \(g/\|g\|_2\); the nonnegative deficit \(\|\chi_t\|_2-\langle\chi_t,g/\|g\|_2\rangle\) integrates to zero. For almost every \(t\) with \(\|\chi_t\|_2>0\), equality in Cauchy–Schwarz makes \(\chi_t\) a positive multiple of \(g\). Hence \(g=c\mathbf1_E\) for some \(c>0\), and \(\rho=(2c^2/\sqrt3)\mathbf1_E\). In particular \(\rho\) is uniform on a measurable set.

For almost every \(t>1/c\) the threshold set has the same density-one representative \(E^1\), so keeping the actual shadow lower bound in the layer-cake argument gives \(\liminf\kappa/\sqrt n\ge c M(E^1)\). Since \(c\sqrt{\pi|E|}=\sqrt{\pi\sqrt3/2}\), this forces \(M(E^1)=\sqrt{\pi|E|}\). Therefore the limiting uniform density is on a mean-shadow extremizer. Disk shape does not follow from the inequality alone. The compact equality theorem in the source applies to compact sets; the classification of Borel equality cases up to area zero is stated as plausible, not proved, in its Corollary 1.3. We make no unconditional disk-shape claim here.
