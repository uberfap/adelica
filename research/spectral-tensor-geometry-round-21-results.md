# Spectral Tensor Geometry round 21: explicit compact extraction and the shadow threshold

[Archived Gemini reply](gemini-round-21-reply.md) · [Round 20 smoothing lemma](spectral-tensor-geometry-round-20-results.md) · [Next bundled prompt](gemini-round-22-prompt.md)

## Grazing lines versus macroscopic slices

The Chebyshev bound in the reply is correct. Its lower bound from a single smoothing ball needs two corrections:

* The set defined by a count in an open disk is open, but in general is a union of **intersections** of disks, not a union of entire radius-\(r/R\) disks.
* If the line goes through \(z\), anchors in \(B(Rz,r)\) can have offset distance almost \(r\); the density of the projected disk translation then tends to zero. Use anchors in \(B(Rz,r/2)\), and \(r\ge4b\) for marks of length at most \(b\). The entire offset interval in the disk convolution then lies where its translation density is \(\gtrsim 1/r\).

For a fixed direction, let \(E_\theta\) consist of rescaled \(z\) where the anchors in \(B(Rz,r/2)\) have summed normal projected length at least \(a\eta\alpha r^2\). For any line through \(z\in E_\theta\) its local anchors contribute at least \(c a\eta\alpha r/R\) to \(J_r\). To sum these bounds along a line without overcounting, integrate with respect to normalized arclength: any anchor is counted along a segment of length at most \(r/R\). Thus
\[
J_r(\theta,s)\ge c a\eta\alpha\,\mathcal H^1(L_{\theta,s}\cap E_\theta)
\]
in normalized coordinates. This gives a useful conditional bound at a macroscopic chord-length threshold. The problem is that \(E_\theta\) depends on the direction, and one still needs a lower bound for the mass of lines with long chords, not merely the raw projections of a set. No uniform approximation to the **full raw shadow** by long chords follows from boundedness and positive area alone: add a thinning long rectangle outside a fixed disk, so the rectangle still contributes a positive extra shadow on an open set of lines avoiding the disk, but its intersection length tends to zero for almost every such line. This does not refute a lower bound by the smaller target \(\sqrt{\pi|E|}\). The previous essential-projection bridge is already rigorous; the new question is its rate.

A **qualitative uniform threshold** for this smaller target does hold in a fixed bounding disk. If it failed for some \(\lambda_j\downarrow0\) and sets \(E_j\) with area bounded below, extract \(\mathbf1_{E_j}\) weak-* in \(L^\infty\) to \(g\in[0,1]\). Their slice integrals converge strongly in \(L^2\) of line space: continuous tests give weak convergence, and the squared norms are the pair integral with kernel \(1/(2|x-z|)\); the near-diagonal contribution is uniformly \(O(\delta)\) by bounded spatial density, and the remaining kernel can be continuously truncated and passed to the weak limit. Then \(\liminf\mu\{\mathrm{slice}(E_j)>\lambda_j\}\ge\mu\{\mathrm{slice}(g)>0\}\), by comparison first with any fixed positive threshold for the limit. The density-one argument and [mean-shadow inequality](https://arxiv.org/abs/2606.10608) bound this below by \(\sqrt{\pi|\{g>0\}|}\ge\sqrt{\pi\int g}\). Mass converges inside the fixed bounding disk. Contradiction. The same compactness argument works for spatially bounded measures with bounded marginal density and marks in a fixed annulus \(a\le|v|\le b\), using the marked kernel and the Fubini positivity argument in rounds 8 and 11. This proves existence of a uniform modulus with these fixed parameters, not an explicit modulus.

## Fully finite compact extraction

**Proved.** For fixed \(A,\epsilon>0\) there are finite, explicitly selectable constants \(P,T\) and \(n_0\) (depending only on \(A,\epsilon\)) so that any \(n\ge n_0\) placement with \(\kappa(X)\le A\sqrt n\) has disjoint pieces \(X_i\subset X\), \(i\le P\), retaining at least \((1-2\epsilon)n\) sites. Each piece is \(s_i\)-separated, lies in a disk of radius \(T s_i\sqrt n\), and has at least \(n/P\) sites after enlarging \(P\) if needed. The total pairwise Crofton overlap correction in round 9 is at most \(\epsilon\sqrt n\), i.e. \(\kappa(X)\ge\sum_i\kappa(X_i)-\epsilon\sqrt n\). This does **not** yet give a finite-size sharp estimate for each compact piece, nor by itself a single dominant piece.

Use **nearest-neighbor anchor counts**, not MST edge counts, so the retained objects are sites. Choose \(K=\lceil (C_0A)^2/\epsilon\rceil+1\) largest dyadic bands as in round 9, and take \(\eta=\epsilon/K\). The round 9 split near/far calculation is finite: for a group of \(s\)-separated anchors with witness lengths at most \(Cs\), any remainder of at least \(\eta n\) contains \(\delta n\) anchors in a ball of radius \(Ts\sqrt n\) for explicit \(\delta=\delta(A,C,\eta)>0,\ T=T(A,C,\eta)\), once \(n\ge n_0(A,C,\eta)\). Using bounds monotone in \(C\), this gives at most \(P_0=K\lceil1/\delta\rceil\) extracted balls in total, before merging; the remainders cost at most \(\epsilon n\). Witness endpoints need not be retained.

Here are two finite gap selections that avoid making the overlap tolerance depend circularly on the extraction radius.

1. **Spatial grouping assuming a fixed upper bound \(C\) on within-group scale ratios.** Obtain the bound \(T\) on extracting radii and \(P_0\) on the count from the preceding paragraph. For any one group, normalize distances of ball centers by \(s\sqrt n\). Start \(D_0\ge1\). Choose successive levels so
\[
D_{\ell+1}>\max\{2D_\ell,\ 2(T+P_0D_\ell),\ 4\pi P_0^2(T+P_0D_\ell)^2/\epsilon\}.
\]
Take more intervals \((D_\ell,D_{\ell+1})\) than possible distinct pairs, and choose an empty one. Threshold those center distances at \(D_\ell\) and merge connected components. Each merged piece fits in a ball of normalized radius \(T+P_0D_\ell\) centered at an original center; centers of different merged pieces in the group have normalized separation at least \(D_{\ell+1}\) (threshold equality can be included at the lower end). The spatial overlap bound of round 9 gives combined same-group loss at most \(\epsilon\sqrt n/2\), using at most \(P_0^2\) pairs. The largest possible merged radius coefficient \(U(C)\) and piece count \(P_0(C)\) are explicit before choosing the empty interval.

2. **Choose separated scale groups before running spatial grouping.** Sort the at most \(K\) retained band lower endpoints. Starting with \(M_0\ge2\), choose \(M_{j+1}>M_j\) large enough that
\[
M_{j+1} \ge 2\pi\, U(2M_j^K)\,P_0(2M_j^K)^2/\epsilon .
\]
Use \(K\) such intervals, so one contains none of the at most \(K-1\) adjacent ratios. Group adjacent bands across ratios at most \(M_j\) for this empty interval. Within each group, witness lengths are at most \(Cs\) with \(C=2M_j^K\) and \(s\) the lowest band endpoint. Distinct groups have spacing lower bounds whose ratio (larger over smaller) is at least \(M_{j+1}\). Now use step 1 with this \(C\). The remaining cross-group loss per pair is at most \(\pi U(C)\sqrt n/M_{j+1}\) by the smaller hull half-perimeter divided by the larger spacing. Summing gives at most \(\epsilon\sqrt n/2\).

Take the maxima of all finitely many bounds from allowable \(j\), with \(P\) large enough to dominate both count and reciprocals of the extracted minimum mass fractions. This proves the claimed finite extraction. The fast-growing recursion is deliberate: choosing a fixed separation ratio first and then allowing extraction radii to grow with it would not, by itself, ensure a small overlap. The **next** non-effective input for an explicit near-minimizer estimate is the sharp compact lower bound (and its rigidity refinement), not clustering these bands and centers. The qualitative proof had already handled clustering via subsequences.
