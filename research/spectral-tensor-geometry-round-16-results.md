# Spectral Tensor Geometry round 16: approaching the square-root patch-radius threshold

[Archived Gemini reply](gemini-round-16-reply.md) · [Round 14 linear patch error](spectral-tensor-geometry-round-14-results.md) · [Next bundled prompt](gemini-round-17-prompt.md)

## Audit

Gemini's independent check of the free-rotation FJM–Morrey estimate is sound. In constructing the patch, edges between vertices both newly assigned still require the good-star argument from round 14, rather than a distance estimate of \(1+O(K\epsilon)\), which would not place them in the \(1+\epsilon\) graph. Positive orientation follows from small absolute positional errors before re-fitting. Uniform dilation gives the lower bound \(K\epsilon\) for any rigid fit: opposite boundary vertices originally \(2K\) apart are \(2K(1+\epsilon)\) apart in the image. This is separate from the root-aligned logarithmic loss.

For the vacancy obstruction, use the sublattice \(L\Lambda\) with integer \(L\), not a literal square sub-grid of the triangular lattice. Take the unit triangular lattice in \(B_R\) and delete its points in \(L\Lambda\), with \(L\to\infty\) and \(R/L^2\to\infty\). The number deleted is \(\Theta(R^2/L^2)\), which dominates the \(O(R)\) disk boundary contribution. For the surviving count \(n\), the actual cap area deficit \(D=\pi(R+1/\sqrt3)^2-(\sqrt3/2)n\) is then \(\Theta(n/L^2)\). Every remaining site has a vacancy within \(O(L)\). In the bulk this follows from the covering radius of \(L\Lambda\); for a root close to the boundary, first move a distance \(O(L)\) inward so the nearest vacancy is still in the disk. An \(o(1)\)-accurate rooted triangular patch of sufficiently large graph radius \(K\gtrsim L\) is impossible: each image of a unit edge has length \(<\sqrt3\) and is an edge of the original unit lattice. Each image triangle is then equilateral, and consistency across faces (with injectivity or orientation) fixes the image to one rigid copy of the rooted lattice graph ball. That ball contains a deleted point. Thus one cannot guarantee radii growing faster than \(d^{-1/2}\), where \(d=D/n\). This is an upper obstruction on the scale, not a proof of the little-oh endpoint.

In the minimum-distance-connected observation, the **boundary term cannot be dropped**. After scaling the minimum separation to one, write \(h=h(\operatorname{conv}X)=\kappa(X)\) and \(r=1/\sqrt3\). The truncated cell sum fits in the parallel body, whose area is at most \(h^2/\pi+2rh+\pi r^2\) by isoperimetry and Steiner's formula (including segment hulls by the usual convention). If \(\kappa(X)\le(\sqrt{\pi\sqrt3/2}+\delta)\sqrt n\) and \(0\le\delta\le1\), the available defect per site is \(O(\delta+n^{-1/2})\), not \(O(\delta)\) in general. The claimed \(O(K^2\delta n/\epsilon)\) exceptional count requires \(\delta\gtrsim n^{-1/2}\); without it use \(O(K^2(\delta+n^{-1/2})n/\epsilon)\).

## Local defect sums improve the growing-radius exponent

For a 1-separated packing, put \(\xi(x)=|W_x|-\sqrt3/2\ge0\), using the truncated Voronoi cell in round 13. In a disk \(\sum_x\xi(x)\le D\). The linear cap penalty implies an absolute \(\tau>0\) and \(C_0<\infty\) such that whenever \(\xi(x)\) is sufficiently small, the \((1+\tau)\)-star at \(x\) has exactly six neighbors, all at lengths in \([1,1+C_0\xi(x)]\). Indeed choose \(\epsilon\) just larger than a suitable multiple of \(\xi(x)\); the cap penalty for having fewer than six edges at that threshold would exceed \(\xi(x)\), and a sufficiently small fixed \(\tau\) caps the degree at six. At zero defect use the limit as \(\epsilon\downarrow0\).

**Variable-error mesh estimate.** Fix \(p>2\). For a root \(x\), let
\[
E_x(K)=\sum_{y\in X\cap B(x,2(K+1))}\xi(y).
\]
There are constants \(c_p,C_p>0\) such that if \(K^{1-2/p}E_x(K)<c_p\), then the rooted graph ball of radius \(K\) of the triangular lattice embeds via nearest-star edges, with positional error at most \(C_p K^{1-2/p}E_x(K)\) after one freely chosen rotation.

To see this retain the fixed small \(\tau<1\). Every site reached within \(K+1\) \((1+\tau)\)-steps is in the physical disk in the definition of \(E_x(K)\), and each has a good six-star, whose length and angular errors are \(O(\xi(y))\). In the growth step use the previous fitted rotation and the known parent edge. Candidate errors at depth \(j+1\) are \(O_p(j^{1-2/p}E_x(K)+E_x(K))\). The absolute smallness condition and 1-separation close repeated candidates and verify every edge, including same-layer edges, by comparing the candidate from its endpoint's star with the assigned neighbor. All faces inherit positive orientation from the current reference embedding. This is exactly the round 14 mesh induction, except that local edge lengths and angular errors have varying bounds.

On each face of the completed layer, the affine derivative has distance to \(SO(2)\) at most a constant times the sum of \(\xi\) over its three vertices: the sides determine the Gram matrix and orientation selects the proper rotation. No vertex belongs to more than six elementary faces. Hence for the piecewise affine interpolation \(u\) on the layer hexagon \(jH\),
\[
\|\operatorname{dist}(Du,SO(2))\|_{L^p(jH)}
\le C \Big(\sum_{\mathrm{image\ vertices}}\xi(y)^p\Big)^{1/p}
\le C E_x(K).
\]
Apply the same [\(L^p\) geometric rigidity estimate](https://arxiv.org/abs/1203.1138) and rooted Morrey estimate as in round 14, now with the actual norm rather than a uniform bound per face. The resulting positional error is \(C_p j^{1-2/p} E_x(K)\), with a new fitted rotation and constants independent of the layer. This resets the induction, proving the estimate. No extra sites in an inner Euclidean disk follows from the lattice covering radius and small positional error as before.

By 1-separation, at most \(O(K^2)\) roots have any given site in their physical sum disk, so the mean of \(E_x(K)\) over roots is \(O(K^2 d)\). Consequently the mean of \(K^{1-2/p}E_x(K)\) is \(O(K^{3-2/p}d)\). When this last expression tends to zero, Markov gives vanishing patch error for all but \(o(n)\) roots, using any error threshold tending to zero slower than that mean. In particular **for every fixed \(\alpha<1/2\)** the conclusion holds for \(K=o(d^{-\alpha})\): choose \(p>2\) fixed sufficiently close to two so \(\alpha(3-2/p)<1\). Constants may depend on \(p\); we have not taken \(p\downarrow2\) along the sequence. Thus the power exponent has supremum \(1/2\) by the vacancy construction, while the guarantee for every \(K=o(d^{-1/2})\) remains open in this proof.

The same improvement applies in the minimum-distance-connected \(\kappa\) subclass using the parallel-body defect bound above in place of disk area. It is not a quantitative transfer to arbitrary placements.
