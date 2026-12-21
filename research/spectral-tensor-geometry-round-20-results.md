# Spectral Tensor Geometry round 20: endpoint audit and finite-size marked smoothing

[Archived Gemini reply](gemini-round-20-reply.md) · [Round 19 endpoint proof](spectral-tensor-geometry-round-19-results.md) · [Next bundled prompt](gemini-round-21-prompt.md)

## Endpoint: independent audit supports the proof

The multiplicity argument and use of the interior estimate before proving larger-patch injectivity are correct. Two points of precision about the alternate audit: the existence and consistency of elementary triangles must be justified, not derived solely from degree six and simple connectedness. The short signed-step frame comparisons in round 19 do this directly. In our bookkeeping the induction controls radius-\(m\) balls by their **centers** (a radius-\(4m\) patch is covered by centers as far as \(4m\) from its center). We retain the padded region from round 19 and its larger physical buffer; the suggested constant \(6K\) does not follow from the alternate bookkeeping. These are not new gaps in the saved proof.

The proposed vacancy-free grain inclusions are speculative: rotating a finite patch in place need not preserve separation from surrounding sites. A deleted guard collar would repair separation and give an obstruction with vacancies, not the claimed vacancy-free construction. The sublattice-vacancy example already justifies the sharp scale obstruction.

## What fails in unmarked mesoscopic smoothing

A count using chosen witness segments is supported on a **subset** of the full threshold shadow \(F_X(t)\); it need not equal it. The two-segment kernel depends on the lengths of both projections in the direction normal to the separation vector. It cannot be replaced by an unmarked Coulomb energy in a sharp statement. Also smoothing bases by radius \(r\) changes their separation vector by \(O(r)\), not by the segment length \(t\), and a hard cutoff at \(r\) introduces boundary terms. A second-moment lower bound alone does not provide the sharp projection-support estimate.

## Finite-size smoothing lemma for the actual marked counts

**Proved.** Fix constants \(B,C,H\). Let \(O_H(R^2)\) segments \(S_i=[y_i,y_i+v_i]\), \(|v_i|\le B\), have bases in \(B(0,CR)\), with at most \(H\) bases counted with multiplicity in any unit disk. Let \(R\ge2\) and \(1\le r\le R\). For lines in normalized coordinates put
\[
J(\theta,s)=R^{-1}\sum_i\mathbf1_{\{L_{\theta,sR}\cap S_i\ne\emptyset\}},\qquad
J_r(\theta,s)=\mathbb E_Z J(\theta,s-u_\theta\cdot Z/R),
\]
where \(Z\) is uniform in the physical radius-\(r\) disk. Then
\[
\|J-J_r\|_{L^2(\frac12 d\theta\,ds)}^2
\le C_{B,C,H}\frac{(1+r)\log(2+R)}{R}.
\]
This is a finite comparison, not a rate to an unknown weak limit. The smoothed count equals the projected density of the marked measure obtained by averaging mass \(R^{-2}\) along each rescaled segment (uniform segment parameter) and convolving the position by \(Z/R\); the projection uses weight \(|v_i\cdot u_\theta|\). Indeed the pushforward of the uniform segment parameter is uniform on the projected interval and multiplying by this weight cancels the projected length, giving exactly the factor \(1/R\). Zero projection lengths contribute zero for almost every offset.

**Proof.** Write \(P(S_i,S_j)\) for the physical Crofton overlap mass. Each squared norm or mixed product between \(J\) and \(J_r\) expands into \(R^{-3}\) times a sum of overlaps, with zero shifts for the first norm, a shift on one segment in the mixed product, and independent shifts on both segments for the second norm. The shifts are only a way of expanding the averages; no independence between original sites is assumed.

For a pair of bases at distance \(D\) larger than a fixed multiple of \(r+B+1\), the exact overlap has leading term
\[
\frac{|v_i\cdot u|\,|v_j\cdot u|}{2D},\qquad
u\perp(y_i-y_j),
\]
with absolute error \(O_B(D^{-2})\) by the marked overlap calculation from round 8. Shifts of size at most \(2r\) change this leading term by at most \(O_B(rD^{-2})\), since the normal changes by \(O(r/D)\) and inverse distance by \(O(r/D^2)\). Hence each far-pair difference between the shifted and unshifted terms is \(O_B((1+r)D^{-2})\). Unit-annulus counting gives an aggregate far bound \(O_{B,C,H}((1+r)\log(2+R))\) per base, since distances are \(O(R)\).

For near pairs, overlap is always bounded by \(O_B((1+\text{base distance})^{-1})\), using the trivial single-segment bound at bounded distance and the angular-band bound otherwise. With no shifts, summing over near pairs yields \(O_{B,H}(1+r)\) per base by annulus counting. With one or two averaged shifts, the relative shift has density \(O(r^{-2})\) supported in \(B_{2r}\). For every displacement \(w\), the expectation of \(1/(1+|w+Z|)\) for this relative shift is \(O(1/r)\): split the integral at distance \(r\), and integrate \(1/(1+|z|)\) over the radius-\(r\) disk on the near part. There are \(O_{B,H}((1+r)^2)\) near bases, so the shifted near sum is again \(O_{B,H}(1+r)\) per base. This includes coincident bases and diagonal terms. Summing \(O(R^2)\) rows and multiplying by \(R^{-3}\) bounds both changes in the expanded inner products; combining them proves the estimate. ∎

**Remaining sharp step.** For any threshold \(\lambda>0\), this gives \(\mu\{J>0\}\ge\mu\{J_r>\lambda\}-\|J-J_r\|_2^2/\lambda^2\). It does not bound \(\mu\{J_r>\lambda\}\) sharply from the smoothed spatial density at a usable \(\lambda\). If the only guaranteed line-section thickness at a smoothing scale \(r/R\) is of order \(r/R\), this \(L^2\) error alone cannot pay for that small a threshold. A quantitative essential-shadow step or a different comparison is still needed before claiming an effective \(\kappa\) deficit bound.
