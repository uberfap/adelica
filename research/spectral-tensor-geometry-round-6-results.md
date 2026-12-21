# Spectral Tensor Geometry round 6: independent audit and subset-shadow theorem

[Archived Gemini reply](gemini-round-6-reply.md) · [Round 5 results](spectral-tensor-geometry-round-5-results.md) · [Round 7 prompt](gemini-round-7-prompt.md)

## Audit

Gemini's bound from a common nondegenerate segment is valid for disjoint or overlapping cell hulls: at \(s_2\), each motif is connected, and component hulls contain the corresponding translated segment. The uniform long-line hitting estimate follows from the compact-torus proof in round 5. The phrase “consecutive lattice sites along a strip” is not needed. Assume the translated sites are distinct whenever identifying \(|X_R|\) with the sum of the motif sizes.

The packing inference from confinement to one Voronoi cell alone is not valid. Two points strictly inside the hexagonal cell can lie near opposite vertices, separated by \(0.9>1/\sqrt2\); the diameter of that cell is \(2/\sqrt3\). A sufficient hypothesis for \(k_i s_i^2\le1\) is that the **full periodic repetition of motif \(i\)** on the unit triangular lattice be \(s_i\)-separated, including across cells. This follows by applying Oler's packing bound in expanding disks. Threshold connectivity alone imposes no such separation.

## Arbitrary subsets of lattice cells: a sharp shadow estimate

**Theorem.** Let \(\Lambda\) have covolume \(A\), let \(E_R\subseteq\Lambda\cap B_R\) be arbitrary, and let \(S\) be a fixed nondegenerate segment. Put \(m_R=|E_R|\) and \(V_R=\bigcup_{y\in E_R}(y+S)\). If \(m_R/|\Lambda\cap B_R|\to f\), then
\[
\liminf_{R\to\infty} M(V_R)/R\ \ge\ \pi\sqrt f.
\]
We use the [mean-shadow isoperimetric inequality](https://arxiv.org/html/2606.10608v2), not a claim about independence of lattice projections.

**Proof.** Translate the whole family by a fixed vector so \(S=[0,\ell v]\), with \(v\) unit; this does not change \(M\). On normalized coordinates let \(x=y/R\), and define the empirical measure \(\nu_R=R^{-2}\sum_{y\in E_R}\delta_{y/R}\) and the function \(J_R(L)=R^{-1}\sum_{y\in E_R}\mathbf1\{L\text{ meets }y/R+S/R\}\). Pass along a liminf subsequence to \(\nu_R\rightharpoonup g(x)\,dx\). Comparison with the full lattice Riemann sum gives \(0\le g\le 1/A\), support in the unit disk, and \(\int g=f\pi/A\). All line offsets involved lie in a fixed bounded interval.

For any continuous test function on line space, integrate it over the interval of offsets for each segment. Uniform continuity shows that \(J_R\) converges weakly against such tests to
\[
J(\theta,t)=\ell |v\cdot u_\theta|\int_{L_{\theta,t}}g\,d\mathcal H^1 .
\]
In fact the convergence is strong in \(L^2(d\mu)\). To check norms, diagonal terms in \(\int J_R^2\,d\mu\) are \(O(R^{-1})\). For distinct rescaled bases \(x,z\), multiplying the line-overlap mass by \(R^2\) gives, uniformly off any fixed neighborhood of the diagonal, the limit kernel
\[
K(x,z)=\frac{\ell^2\,|v\cdot u(x,z)|^2}{2|x-z|},
\]
where \(u(x,z)\) is a unit normal to \(z-x\). Indeed parameterize lines by the two points \(p=x+av/R,\ q=z+bv/R\), \(0<a,b<\ell\). Away from the parallel degeneracy, the Jacobian of \((a,b)\mapsto(\theta,t)\) in \(d\theta\,dt\) is \(|v\cdot u(p,q)|^2/(R^2|p-q|)\), obtained by differentiating \(u\cdot p=u\cdot q=t\). The map is injective almost everywhere; if the parallel segments are collinear their overlap in line space has measure zero and the kernel also vanishes. The factor \(1/2\) is the Crofton normalization. For near pairs, the round 3 segment-overlap estimate bounds the scaled kernel by \(C/|x-z|\) with \(C\) depending only on the segment and lattice, and shell counting gives \(R^{-2}\sum_{0<|x-z|<d}|x-z|^{-1}=O(d+R^{-1})\), uniformly in \(x\). The corresponding continuum bound follows from bounded density. Truncating near the diagonal, using product weak convergence, and removing the truncation gives the limit \(\iint K(x,z)g(x)g(z)\,dx\,dz\). This is precisely \(\|J\|_2^2\): in the squared line integrals use \(x=t u+a u'\), \(z=t u+b u'\); their Jacobian in \((\theta,t,a,b)\) is \(|a-b|=|x-z|\). Thus weak convergence plus norm convergence gives strong \(L^2\) convergence.

Consequently \(\liminf\mu\{J_R>0\}\ge\mu\{J>0\}\), by considering \(\{J>\eta\}\) and then \(\eta\downarrow0\). Let \(E\) be the set of density-one points of \(\{g>0\}\); \(|E|\ge f\pi\). For each \(\theta\), let \(Z_\theta\) be the measurable set of offsets where the line integral of \(g\) is zero. Fubini gives \(|E\cap\pi_\theta^{-1}(Z_\theta)|=0\). No density point of \(Z_\theta\) can be the projection of a point in \(E\): at such a point the inverse image of \(Z_\theta\) has planar density one as well, by bounding the complement inside a disk by the corresponding strip measure. Almost every point of \(Z_\theta\) is a density point. Hence the positivity set for the slice integral contains \(\pi_\theta E\) up to null sets. The one exceptional normal direction perpendicular to \(v\) contributes nothing. It follows that \(\mu\{J>0\}\ge M(E)\ge\sqrt{\pi|E|}\ge\pi\sqrt f\), proving the claim. In original coordinates \(\mu\{J_R>0\}=M(V_R)/R\).

## Two motif types: common segment no longer required

For type \(i\), choose any fixed nondegenerate segment in its hull, and use the theorem on the corresponding subset of bases; fixed translations of those segments do not affect the proof. At \(s_1\) the type-1 shadow yields the claimed \(\pi\sqrt f\) liminf after division by \(R\). At \(s_2\), use the two strong limits jointly on a subsequence. The densities satisfy \(g_1+g_2=A^{-1}\mathbf1_{B_1}\) almost everywhere because all lattice cells are used. Thus almost every line through the disk has a positive hit-count limit for at least one type, and \(F(s_2)/R\to\pi\). Distinct segment directions only exclude finitely many normals. Applying layer cake yields
\[
\liminf \frac{\kappa(X_R)}{\pi R}\ \ge\ b+(a-b)\sqrt f,\qquad
a=1/s_1,\quad b=1/s_2.
\]
If \(k_i s_i^2\le1\) separately, this lower bound is at least \(\sqrt{f k_1+(1-f)k_2}\): its square minus \(fa^2+(1-f)b^2\) is \(2b(a-b)(\sqrt f-f)\ge0\). Since the total number of sites is \(M_R(f_R k_1+(1-f_R)k_2)\), this rules out beating \(\sqrt{\pi\sqrt3/2}\) in this class, even with no overlap between the motif hulls, unequal sizes, and adversarial cell choices. If the fractions do not converge, pass to convergent subsequences.

This does not settle motifs failing either packing condition, nor the unrestricted sharp discrete bound. Close intercell pairs could supply extra low-threshold shadow, but a general estimate of that gain is still needed.
