# Gemini round 5 prompt

**Spectral Tensor Geometry, round 5: prove the discrete bridge, not the projection theorem.** No code or repo access needed. Work through the tasks in order; give a proof or explicit obstruction, not just heuristics.

Karasev–Petrunin–Plakhov, [arXiv:2606.10608v2](https://arxiv.org/abs/2606.10608), already prove the mean-shadow inequality for all planar Borel sets: (M(E)=\tfrac12\int_0^\pi|\pi_\theta E|\,d\theta\ge\sqrt{\pi |E|}). It uses actual projections. If you cannot open the paper, take this theorem as given.

For distinct sites (X), let (d_X(L)) be the shortest pair separated by line (L) (infinity for a trivial cut), and let (d\mu=\tfrac12d\theta\,dt). Then (\kappa=\int d_X(L)^{-1}\,d\mu=\int_0^\infty F_X(s)s^{-2}ds), where (F_X(s)=M(U_s)) and (U_s) is the union of the convex hulls of the components of the graph with distance threshold (s) (singletons have zero shadow). We know the right order (Θ(\sqrt n)); the triangular-lattice disk gives candidate leading constant (\sqrt{\pi\sqrt3/2}).

1. Try to prove the sharp discrete lower bound. Extract a usable multiscale inequality from (F_X(s)\ge\sqrt{\pi |U_s|}) and planar packing. Specify how you handle skinny components and hull overlaps. If raw hull areas are inadequate, introduce a thickened or mesoscopic proxy and prove its Crofton error bound. Give an explicit finite or asymptotic inequality even if the sharp constant remains out of reach.
2. Attack the conjecture independently: construct and analyze a genuine two-scale family that could beat the lattice disk, or prove a lower bound excluding a precisely stated two-scale class. Track actual projection overlap. Weak convergence of the empirical measure is not enough: replacing every lattice site by a microscopic pair preserves the limiting density but can make (\kappa=\Theta(n)).
3. Separately audit efficient certificate *synthesis*. Polynomial-bit witness existence does not imply a polynomial-time search. Starting from the support-function evaluation (h(P;x)), provide the actual weak separation/optimization reduction for the balanced entropy-flow dual, including precision, relative interior, vanishing coefficients, and exact rational repair. If a link is missing, isolate it.

End with a short ledger: proved, conditional, falsified, open.
