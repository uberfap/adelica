# Spectral Tensor Geometry round 22: explicit threshold shadow bounds

[Archived Gemini reply](gemini-round-22-reply.md) · [Round 21 qualitative uniform threshold](spectral-tensor-geometry-round-21-results.md) · [Next bundled prompt](gemini-round-23-prompt.md)

Write \(M_\lambda(E)=\mu\{L:\mathcal H^1(E\cap L)>\lambda\}\) for the threshold Crofton shadow, with \(d\mu=\tfrac12\,d\theta\,dt\).

## Audit: diameter is necessary; the angular reduction is valid

For a rectangle of length \(L\) and height \(h=A/L\), a slice longer than \(\lambda\) requires a line angle to the long side at most \(\alpha_0=\arcsin(h/\lambda)\) (when \(h<\lambda\)). Its offset width at angle \(\alpha\) is \(L\sin\alpha+h\cos\alpha\). Including the two angular intervals and the Crofton factor gives
\[
M_\lambda(E)\le L(1-\cos\alpha_0)+h\sin\alpha_0
\le Lh^2/\lambda^2+h^2/\lambda \longrightarrow 0
\]
for fixed \(A,\lambda>0\). This verifies Gemini's obstruction when the containing diameter is **not** fixed. The compact-step problem explicitly fixes a bounding disk, so this is not a counterexample to that problem.

For a measurable direction field of probability measures \(\nu_z\) on the unit circle, put \(w(z,\theta)=\int |v\cdot u_\theta|\,d\nu_z(v)\). For \(0<\alpha<1/4\), \(w(z,\theta)<2\alpha\) implies at least half the mark mass has \(|v\cdot u_\theta|<4\alpha\). For each \(v\) the latter directions have length \(2\arcsin(4\alpha)\le4\pi\alpha\), so Fubini gives angular bad measure at most \(8\pi\alpha\) for each \(z\). If a line's unweighted slice length exceeds \(\lambda\) and its weighted slice integral is at most \(\alpha\lambda\), then more than half of its slice lies in the angular bad set. Integrating using \(dA=dt\,ds\) at each direction, and the factor \(1/2\) in \(d\mu\), yields
\[
\mu\{L:\textstyle\int_{E\cap L} w\,ds>\alpha\lambda\}
\ge M_\lambda(E)-8\pi\alpha |E|/\lambda.
\]
Positive mark lengths bounded below by \(a_0\) simply change the target threshold to \(a_0\alpha\lambda\). This is an explicit reduction, not a sharp unweighted threshold theorem.

## Sharp explicit threshold estimate for convex sets and finite unions

**Convex case.** Let \(E\subset B_R\) be a compact convex body of area \(A>0\). At each direction its slice length is a concave function of offset on an interval of width \(w\le2R\), since the top endpoint is concave and the bottom endpoint convex. The maximum length \(b\) is at least \(A/w\). Comparing the concave graph to the chords from one maximizing point to the two endpoints (where limiting lengths are nonnegative), the offset measure lost at threshold \(\lambda\) is at most \(w\min(1,\lambda/b)\le \lambda w^2/A\). Therefore
\[
M_\lambda(E)\ge M(E)-2\pi R^2\lambda/A
\ge \sqrt{\pi A}-2\pi R^2\lambda/A.
\]

**Finite union case.** Let \(E\) be any union of at most \(m\) compact convex sets in \(B_R\), not necessarily disjoint, and \(A=|E|\ge a>0\). Discard pieces of area below \(b>0\), losing at most \(mb\) of area. For the retained union \(U\), an offset hitting \(U\) but not giving slice length \(>\lambda\) must be a below-threshold hit for at least one retained convex piece. The individual losses give \(M_\lambda(E)\ge M(U)-2\pi m R^2\lambda/b\). If \(mb\le a\), the mean-shadow theorem and \(\sqrt A-\sqrt{A-mb}\le mb/\sqrt a\) yield
\[
M_\lambda(E)\ge \sqrt{\pi A}-\sqrt\pi\,mb/\sqrt a-2\pi mR^2\lambda/b.
\]
Taking \(b\) proportional to \(\sqrt\lambda\) with the fixed \(R,a\) gives explicit \(O_{R,a}(m\sqrt\lambda)\) loss for small \(\lambda\). This approaches the sharp constant for fixed \(m\). It does not extend directly to arbitrary measurable \(E\) by choosing increasingly many pieces at no controlled rate.

## Explicit nonsharp bound for arbitrary measurable sets in the disk

Let \(f(\theta,t)\) be the slice length and \(r_A=\sqrt{A/\pi}\). Fubini gives \(\int f\,d\mu=\pi A/2\). The squared slice identity is
\[
\int f^2\,d\mu=\iint_{E\times E}\frac{dx\,dy}{2|x-y|}.
\]
By the [Riesz rearrangement inequality](https://www.math.utoronto.ca/almut/rearrange.pdf), this is maximized at the equal-area disk; its chord formula gives \(8\pi r_A^3/3\). All lines meeting \(B_R\) have measure \(\pi R\), so removing the slice range \(0<f\le\lambda\) loses at most \(\pi R\lambda\) in the first moment. Cauchy–Schwarz gives the finite bound
\[
M_\lambda(E)\ge
\frac{(\pi A/2-\pi R\lambda)_+^2}{8\pi r_A^3/3}.
\]
At threshold zero this is \((3\pi^2/32)\sqrt{\pi A}\), approximately \(92.5\%\) of the sharp constant. The strict loss comes from using Cauchy–Schwarz; even the disk's chord lengths are not constant. The qualitative sharp uniform threshold bound in round 21 remains valid, but an explicit sharp modulus for arbitrary bounded measurable sets is not obtained here.
