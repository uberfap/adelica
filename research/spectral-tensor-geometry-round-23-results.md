# Spectral Tensor Geometry round 23: sharper convex threshold loss

[Archived Gemini reply](gemini-round-23-reply.md) · [Round 22 threshold bounds](spectral-tensor-geometry-round-22-results.md) · [Next bundled prompt](gemini-round-24-prompt.md)

Write \(M_\lambda(E)\) for Crofton mass of lines with \(E\)-slice length greater than \(\lambda\), and \(M(E)\) for raw mean shadow.

## Audit: what the examples actually obstruct

* The thin-component discard argument is valid and reproduces the round 22 \(O_{R,a}(m\sqrt\lambda)\) result. No inradius theorem is needed: the maximum chord length is at least component area divided by its directional projection width. A convex set of small area need not have small perimeter, exactly as with the needle in the reply.
* A disk of radius \(r\) has \(M_\lambda=\pi\sqrt{r^2-\lambda^2/4}\) for small \(\lambda\), so the loss relative to \(\sqrt{\pi A}\) is \(\pi\lambda^2/(8r)+O_r(\lambda^4)\). This proves an unavoidable **quadratic**, not linear, loss in any claimed uniform bound that includes that disk.
* A fixed square has a strictly positive isoperimetric gap \(M(E)-\sqrt{\pi A}\). Its linear short-chord loss relative to \(M(E)\) is absorbed by that fixed gap for small \(\lambda\). It therefore does not prove a linear obstruction relative to the sharp area bound. The reply does not give a \(\lambda\)-dependent replacement proving one.
* The comb argument as given does not control the sum of the lengths of many short chords on one line. A simpler raw-shadow counterexample uses one rectangle: in a fixed bounding disk with room around a fixed smaller disk, place a disjoint rectangle of fixed positive length and width \(\lambda^2\), reducing the disk radius slightly to keep the total area fixed. An open set of lines through the limiting segment avoids the disk and contributes a fixed extra raw shadow. At threshold \(\lambda/2\), the rectangle contributes \(o(1)\) by the thin-rectangle angular bound. Since a line with total slice \(>\lambda\) must give slice \(>\lambda/2\) in at least one piece, the threshold shadow tends to the base disk shadow. Thus there is no uniform modulus relative to the raw shadow, even for this two-component family. This does not refute a modulus relative to \(\sqrt{\pi A}\).

## An improved sharp-area modulus for convex bodies

**Proved.** For a compact convex body \(C\subset B_R\) with \(A=|C|\ge a>0\), there is a constant depending only on \(R,a\) such that, for sufficiently small \(\lambda>0\),
\[
M_\lambda(C)\ge\sqrt{\pi A}-C_{R,a}\lambda^{4/3}.
\]
Thus the unavoidable deficit for convex bodies is between the quadratic disk example and this \(4/3\)-power upper bound. In particular a linear obstruction in this convex class is impossible.

**Proof.** Put \(r_0=\sqrt{A/\pi}\), \(b=M(C)/\pi\), and \(\Delta=M(C)-\sqrt{\pi A}\ge0\). The planar [support function formulas](https://dcn.nat.fau.eu/using-the-support-function-for-optimal-shape-design/) give \(M(C)=\tfrac12\int p\) and \(A=\frac12\int(p^2-(p')^2)\), both over \([0,2\pi]\). Translations add only first harmonics, so center these to zero and write \(p=b+u\), with mean and first harmonics of \(u\) zero. The formula for area and the Fourier bound \(\int u^2\le\frac14\int(u')^2\) imply
\[
\frac38\int (u')^2\le\pi b^2-A=(b+r_0)\Delta\le 2R\Delta.
\]
The mean-zero property and Cauchy–Schwarz yield \(\|u\|_\infty\le C_R\sqrt\Delta\). Therefore \(C\) lies between concentric disks of radii \(r_-=b-\|u\|_\infty\) and \(r_+=b+\|u\|_\infty\), and their radius gap \(\gamma=r_+-r_-\) is \(O_R(\sqrt\Delta)\). For \(\Delta\) below a fixed \(R,a\)-dependent threshold, \(r_-\ge\frac12\sqrt{a/\pi}\) and \(\gamma\le r_-/4\).

Fix a slicing direction and let one endpoint of the projected interval be \(h\) in its outward normal coordinate, so \(r_-\le h\le r_+\). Pick a supporting point of \(C\) at that offset. Take the inner-disk chord at coordinate \(r_--v\), where \(v=\gamma+\lambda^2/r_-\); for small \(\lambda\) this is at most \(r_-/2\). Its length \(\ell=2\sqrt{2r_-v-v^2}\) exceeds \(\lambda\). The convex hull of this chord and the supporting point is in \(C\); the interpolated chord has length \(\lambda\) at an inward offset of
\[
s_0=\lambda(h-r_-+v)/\ell
\le C_{R,a}\big(\lambda\sqrt{\gamma}+\lambda^2\big).
\]
The same argument applies at the other projection endpoint. Concavity of chord length implies that the short-chord offsets lie in the two end intervals of these widths, up to null offsets. In the symmetric equality case where a chord is exactly \(\lambda\), the chosen inner-disk chord is strictly longer, so concavity still gives the strict threshold on the intervening open interval. Integrate over directions to bound raw shadow loss by \(C_{R,a}(\lambda\Delta^{1/4}+\lambda^2)\). Hence
\[
M_\lambda(C)\ge\sqrt{\pi A}+\Delta-C_{R,a}(\lambda\Delta^{1/4}+\lambda^2).
\]
Young's inequality bounds \(C_{R,a}\lambda\Delta^{1/4}\) by \(\Delta/2+C'_{R,a}\lambda^{4/3}\). If \(\Delta\) lies above the fixed small-gap threshold, the round 22 uniform linear raw-loss bound \(2\pi R^2\lambda/A\) is absorbed by \(\Delta\) for small \(\lambda\). This proves the estimate uniformly. ∎

This argument exploits a convex support-function stability estimate and a cone lying inside the set. It supplies neither an explicit sharp modulus for arbitrary bounded measurable sets nor the conjecturally optimal convex modulus.
