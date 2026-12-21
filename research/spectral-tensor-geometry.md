# Spectral Tensor Geometry: archived research notes

> **Archived research snapshot.** The active programme is named **Spectral Tensor Geometry**. Its notes and manuscript drafts live in the private research workspace. This branch is retained for provenance; the library and its release history are unchanged. For the original wording of the archived reviews and prompts, use the pre-migration snapshot [`fd4b040c5ac9`](https://github.com/uberfap/adelica/tree/fd4b040c5ac9ca260c1f274f48ab4886e2f797bf/research).

Draft for independent review. No novelty claim, release commitment or change to the adelica API. See the [model and examples](../README.md), [anchored verifier example](../examples/anchored_certificate.rs) and [Arithmetic tensor geometry](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026). The arguments below concern the restricted grammar defined here.


## Round-three continuation

- [Research handover](spectral-tensor-geometry-round-3-handover.md)
- [Gemini's independent review](gemini-round-3-reply.md)
- [Checked results, corrections and further proofs](spectral-tensor-geometry-round-3-results.md)

The original draft below is retained for provenance. Use the checked results for the current proved/conjectural distinction.

## A candidate sharp comparison

Use distinct labeled planar sites, base-two logs and unordered proper cuts. Write $h(P)$ for convex hull half-perimeter (distance on a pair, zero on a singleton). Integrate lines with normal angle in $[0,\pi)$ and signed offset using $d\theta\,dt/2$. Let $\lambda_A$ be the mass inducing cut $A$. Lines through sites are null. Restricting lines to a child placement preserves its proper cut masses. By the width formula the total mass is $h(P)$ and the mass separating a pair is its distance.

Write $r(A)$ for flattening rank and $S$ for spectral cost. A trivial restricted cut always has rank one. Units have rank one and zero cost. A shared diagonal of size $d$ on $P$ has rank $d$ when split and cost $h(P)\log_2 d$. Trivial extensions restrict cuts and preserve cost. Independent products (possibly overlapping in sites) multiply ranks and add costs. Positive integer powers repeat products. A full block sum on a common placement with positive integer counts $m_j$ has proper rank $\sum_j m_jr_j$ and cost

$$
S=F_\Delta(S_j)=\Delta\log_2\sum_j m_j2^{S_j/\Delta},\qquad \Delta=h(P).
$$

On a singleton the cost is zero. Ordinary sums are excluded.

**Claim.** With $n\ge2$ root sites and $I=\sum_A\lambda_A\log_2 r(A)$,

$$
S\le I\le(n-1)S.
$$

**Lower inequality.** Diagonals give equality by the width formula. Extensions, products and powers preserve the inequality by restriction and linearity. For a sum with positive scale, average the convex function $z\mapsto\log_2\sum_j m_j2^{z_j}$ on child log ranks under probabilities $\lambda_A/\Delta$. Jensen gives $I\ge F_\Delta(I_j)\ge F_\Delta(S_j)$. Zero scale is immediate. More precisely, with $q_j\propto m_j2^{S_j/\Delta}$ and $p_{Aj}\propto m_jr_j(A)$, expansion of base-two relative entropy gives

$$
I-S=\sum_jq_j(I_j-S_j)+\sum_A\lambda_A D_2(q\Vert p_A).
$$

Equality requires both child equality and agreement on every positive-mass cut.

**Upper inequality.** Fix a root cut and let $\delta$ be the shortest distance across it. Induct at each node on $S\ge\delta\log_2 r$ using the restricted cut. Unsplit nodes are immediate. For split diagonals the hull half-perimeter dominates every support distance. Products, powers and extensions follow directly. For a split sum $\Delta\ge\delta$. The Gibbs formula

$$
F_t(z)=\max_{q\in\mathrm{simplex}}\left[\sum_jq_jz_j+t\sum_{j:q_j>0}q_j\log_2(m_j/q_j)\right]
$$

shows monotonicity in every input and in positive scale. Thus $S\ge F_\delta((\delta\log_2 r_j)_j)=\delta\log_2 r$.

Fix any Euclidean minimum spanning tree. The tree path joining a closest crossing pair must cross the cut, and no path edge can be longer than that pair by exchange. Thus some crossing tree edge has length $\delta_A$. Summing over all crossing tree edges only enlarges its reciprocal. Hence

$$
I\le S\sum_A\lambda_A/\delta_A
\le S\sum_{e\in M}\ell_e^{-1}\sum_{A:e\text{ crosses }A}\lambda_A
=(n-1)S.
$$

This also covers zero cost without division by $S$.

**Sharpness.** On $0,1,\ldots,n-1$ on a line, take a full block sum of the $k=n-1$ adjacent wires of common cardinality $d$, each extended to all sites. Connectivity here refers to the union of wire supports. Each positive-mass cut has mass one and splits one wire. Thus

$$
S=\log_2d+k\log_2 k,\qquad I=k\log_2(d+k-1).
$$

For $n=3,d=2$ this gives $S=3$ and $I=2\log_2 3$. For fixed $n$, $I/S\to k$ as $d\to\infty$. Binary wire powers inside each block suffice in the abstract model. This limit assumes no fixed work budget. For two sites equality holds throughout.

## Anchored optimization

Half-perimeters are convex by integrating directional widths. The Gibbs formula then gives convexity inductively on the continuous extension to collisions, with labels retained. When a placement collapses, its supported children tend to zero and the sum cost lies between the largest child cost and that cost plus $\Delta\log_2\sum_jm_j$. Distinct placements alone form a nonconvex domain. Separate an infimum from an attained minimum.

Regression problem: anchor $A=(-4,0),B=(4,0),C=(0,3)$ and vary $P$. Sum the three extended binary wires from anchors to $P$. Inside the triangle the common scale is 9. On the symmetry axis near the numerical minimizer the objective is

$$
9\log_2(2\cdot2^{\sqrt{16+y^2}/9}+2^{(3-y)/9}).
$$

At $y\approx1.71815224$ the estimate is 17.67270455. Take probabilities $(14,14,11)/39$ and directions $(257,110)/280,(-257,110)/280,(0,-1)$. Their norms are at most one and their weighted sum vanishes. Applying Gibbs with scale at least 9 and bounding each distance by its directed projection gives the analytic lower bound $679/195+9H_2(q)\approx17.66766688$, where $H_2$ is Shannon entropy in bits. Decimal evaluations are illustrative. No verifier acceptance or certified decimal bracket is claimed.

## Proposed application

Keep adelica as the library. Start a separate research tool with anchored optimization and automatic rational witness generation. Accept bounds only after verifying the same expression, anchors and admissible primal point. Record unresolved cases and export replayable evidence. Then add bounded expression enumeration, counterexample minimization, interactive geometry and independent proof checking. First investigate strong duality, rational density and the actual verifier's expressive limits. A finite search can refute a universal claim with a valid witness. Exhaustion establishes only the stated finite case.
