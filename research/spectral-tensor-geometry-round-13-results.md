# Spectral Tensor Geometry round 13: truncated Voronoi cells and local lattice patches

[Archived Gemini reply](gemini-round-13-reply.md) · [Round 12 packing penalty](spectral-tensor-geometry-round-12-results.md) · [Next short audit prompt](gemini-round-14-prompt.md)

## Two details in the alternate packing proof

Let \(r=1/\sqrt3\), and let \(W_x=V_x\cap B(x,r)\) for a site of a 1-separated set. The assertion that caps have disjoint interiors needs a direct argument: disjoint chord lines alone would not exclude nested caps. If a point \(q\) in the open radius-\(r\) disk about \(x\) belonged to the caps for both \(y\) and \(z\), then \(x,y,z\) would all lie in \(B(q,r)\). With \(\bar p\) their centroid, the variance identity gives
\[
3\le |x-y|^2+|x-z|^2+|y-z|^2
=3\sum_{p=x,y,z}|p-\bar p|^2
\le3\sum_{p=x,y,z}|p-q|^2<9r^2=3,
\]
a contradiction. The same argument excludes positive arc overlap on the circle, since if both cap inequalities are strict on a point of the circle they remain strict just inside it.

For \(d_j<2r\) let \(\theta_j=\arccos(d_j/(2r))\in(0,\pi/6]\) be half the cap angle. The remaining arc angle is \(\Phi=2\pi-\sum_j2\theta_j\), and integration of the disjoint caps gives
\[
|W_x|-\frac{\sqrt3}{2}=
\Phi\,\psi(0)+\sum_j 2\theta_j\,\psi(\theta_j),\qquad
\psi(u)=\frac{\sin(2u)}{12u}-\frac{\sqrt3}{4\pi}.
\]
Here \(\psi(0)\) is the continuous extension. The function decreases strictly on \([0,\pi/6]\) and vanishes at \(\pi/6\), so every site has \(|W_x|\ge\sqrt3/2\). For any fixed \(0<\epsilon<2/\sqrt3-1\), put \(\theta_\epsilon=\arccos((1+\epsilon)/(2r))\). If at most five neighbors have distance at most \(1+\epsilon\), the angles of those caps sum to at most \(5\pi/3\). On the remaining at least \(\pi/3\) of angular measure, including both longer-distance caps and unused arcs, the penalty coefficient is at least \(\psi(\theta_\epsilon)>0\). Therefore
\[
|W_x|-\sqrt3/2\ \ge\ (\pi/3)\psi(\theta_\epsilon).
\]
This is the missing step in the reply's final remark: counting all caps by itself only guarantees neighbors within \(2/\sqrt3\), not within \(1+\epsilon\). If there are no near neighbors at all, the same argument gives the stronger factor \(2\pi\) in place of \(\pi/3\). Larger \(\epsilon\) follows by monotonicity using a smaller one. Summing over the disjoint \(W_x\subset B(0,R+r)\) gives the claimed linear penalties and, at density \(2/\sqrt3\), all but \(o(n)\) sites have **six** neighbors within \(1+\epsilon\) for each fixed \(\epsilon>0\).

## Almost all fixed-radius rooted neighborhoods are triangular

**Proved.** Consider any sequence of 1-separated \(X_n\subset B_{R_n}\) with \(n/(\pi R_n^2)\to2/\sqrt3\). For any fixed \(T>0\), for all but \(o(n)\) roots \(x\), after a rotation about \(x\), every unit triangular lattice site of radius at most \(T\) is \(o(1)\) from a point of \(X_n-x\), and conversely every point of \(X_n-x\) of radius at most \(T\) is \(o(1)\) from a site of that lattice. Distances are to the untruncated configurations, which avoids forcing a match on the wrong side of an exactly prescribed circle.

Choose by a diagonal argument a decreasing \(\epsilon_n\to0\) so that only \(o(n)\) sites fail the six-neighbor property at \(\epsilon_n\). Packing implies each bad site lies at distance at most \(L\) from \(O_L(1)\) roots for any fixed \(L\). Thus almost every root has no bad site within \(L\). If the asserted approximation failed along a sequence of such roots, translate them to zero and extract a locally convergent subsequence of the 1-separated configurations, using diagonal compactness on bounded neighborhoods (or their distance functions). Every limiting site strictly inside radius \(L\) has six distinct unit neighbors: the six witness points survive a subsequence by boundedness and their pairwise distances remain at least one. Around a site these six unit vectors have successive angles at least \(\pi/3\) and sum to \(2\pi\), so they form a regular hexagon.

At zero this fixes a rotated unit triangular lattice. At a known neighboring site, the already-known reverse unit edge fixes the entire orientation of its hexagon modulo \(60^\circ\), which does not change the lattice. Induct along lattice steps out to a finite graph-radius patch containing all lattice sites within Euclidean distance \(T+1\), taking \(L\) larger than this graph radius plus one. Such a finite graph radius exists since the unit lattice graph is connected and bounded disks contain finitely many lattice sites. Any additional site within \(T\) would be at distance at most \(1/\sqrt3<1\) from a lattice site inside \(T+1\) by the lattice covering radius. It therefore must coincide with that lattice site. This exact local rigidity of every subsequential limit contradicts failure of the approximation, and yields errors tending to zero uniformly over roots with no bad site within \(L\). No conclusion about a single common orientation across the whole disk follows.
