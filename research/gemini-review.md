# Independent mathematical review of adelica and adeliscope

Act as a skeptical research mathematician. Give proofs or counterexamples, prioritize the first three problems, and pursue the strongest results you can establish. Skip product advice. Read the [draft](https://github.com/uberfap/adelica/blob/49e798ca767527135d68c6cbee6d7ea1063847c4/research/adeliscope.md), [source](https://github.com/uberfap/adelica/tree/49e798ca767527135d68c6cbee6d7ea1063847c4) and [preprint](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026) if accessible. State what you actually inspected. The following model suffices for an independent derivation.

Use n distinct labeled planar sites. Write h for convex hull half-perimeter, distance on a pair and zero on a singleton. Unordered proper cut A has line mass λ_A under dθ dt / 2 for normal angle in [0,π) and signed offset t. Ignore lines through sites. Define I = Σ λ_A log₂ r(A), where r is flattening rank. Trivial restricted cuts always have rank one.

A unit costs zero and has rank one. A shared diagonal of cardinality d on P costs h(P) log₂ d and has rank d when split. Trivial extension preserves cost and restricts cuts. Independent products on possibly overlapping sites multiply ranks and add costs. Positive integer powers repeat products. A full block-disjoint sum with positive integer counts m_j on a common placement P has proper rank Σ m_j r_j(A) and spectral cost S = Δ log₂ Σ m_j 2^(S_j/Δ), Δ = h(P). Use zero cost on a collapsed placement. Allow arbitrary finite nesting and shared subexpressions. No untagged sums or general contractions.

## 1. Sharp comparison and rigidity

Independently prove or refute S ≤ I ≤ (n−1)S. Audit restriction of line masses, trivial cuts, multiplicities and zero costs. The proposed lower proof uses Jensen. The upper proof claims S ≥ δ_A log₂ r(A) for shortest crossing distance δ_A by induction and Gibbs scale monotonicity. A fixed Euclidean MST should contain a shortest edge for each cut, giving Σ λ_A/δ_A ≤ n−1 by integrating tree edge crossings. Check ties and degenerate geometry.

For k=n−1 equally spaced adjacent d-ary wires on a line, individually padded to all sites and combined by full block sum, check S = log₂ d + k log₂ k and I = k log₂(d+k−1). Does this settle sharpness even for connected degree-two wire supports? For n>2 and S>0 can any finite expression attain the upper endpoint? Characterize equality and near-extremizers. Does near-saturation force near-collinearity after normalization, or can multiple length scales defeat rigidity? Determine the best constant for a fixed placement. Is Σ λ_A/δ_A itself sharp? What changes for bounded expression size, genuinely noncollinear configurations or fixed cardinalities with unbounded powers?

## 2. Convexity, attainment and strong duality

Fix distinct rational anchors and allow other labels to move. Prove or disprove convexity of S on the collision-allowing continuous extension. Prove when its minimum equals the distinct-site infimum. Can projection onto the anchor hull always reduce cost? Treat zero or one anchor, isolated labels, collisions, collinearities, uniqueness and escape to infinity.

Derive an explicit dual using Gibbs probabilities at sums, entropy rewards weighted by placement half-perimeters, and arc support forces from integrated widths. Retain the variable outer scale. Explain when freezing it at the anchor hull is exact and when it loses sharpness for nested placements. Handle repeated DAG nodes and products. Prove weak and strong duality, dual attainment and complementary slackness under precise assumptions. Justify every minimax exchange and the exact cancellation of forces at free sites. Give a finite formulation if possible.

## 3. Rational certificate completeness

For every ε>0, does an exact rational lower witness exist within ε of the infimum, together with a distinct feasible rational primal placement within ε? Separate unrestricted mathematical witnesses, the current verifier schema and fixed machine budgets. Address rational probabilities, rational unit-circle arc endpoints, logarithmic lower bounds, saturated norms and exact balance after rounding. Density of individual parameters does not imply density under balance constraints. Give a constructive repair proof, explicit obstruction or smallest counterexample. Seek bit-size, arc-count and runtime bounds. Can a sequence of certificates distinguish non-attainment from poor convergence?

Check the three binary wires from A=(-4,0), B=(4,0), C=(0,3) to a free P, padded and summed. Verify the proposed axis optimum y≈1.71815224 and cost ≈17.67270455. Test q=(14,14,11)/39 and vectors (257,110)/280, (−257,110)/280, (0,−1). Derive or correct the lower bound 679/195 + 9H₂(q), where H₂ is Shannon entropy in bits. Supply rigorous rational endpoints, then try to close the gap below 10⁻⁶. Distinguish an analytic witness from an actual verifier input.

## 4. Gap structure and discovery

Derive the full recursive KL decomposition with grouped weights q_j proportional to m_j 2^(S_j/Δ) and p_Aj proportional to m_j r_j(A). Check the divergence direction and inherited gaps. Characterize I=S, including nonidentical blocks with proportional profiles. Quantify near-equality with tiny cut masses or tiny child probabilities. Under bounded integer coordinates and grammar size, bound the smallest positive gap. Can partial revelation of cut labels yield a monotone hierarchy of intermediate bounds? Audit the order of limits in the tiny-disjoint-edge example and the finite regular-star ratio.

## 5. Other structural questions

Can k exceptional supports outside a laminar backbone give a fixed-parameter exact minimum-cut algorithm preserving canonical ties? Define the parameter, account for rank-neutral supports and nested sums, and prove any complexity claim. Find minimal failures of pairwise maximum-tree brackets and stronger certificates. Establish field independence for the structured grammar and identify what signed or overlapping sums change. For repeated exact cubic sparse pivots, bound fill and coefficient growth or exhibit failure families. Which two-error experiments actually meet the theorem hypotheses? Under what explicit routing assumptions do shared-index costs bound GHZ distribution costs?

Report each result as proved, refuted, conditional or open. Give small reproducible examples and identify the first failed step in any defective proof. Separate prior literature from independent deductions. Do not claim novelty without evidence. If space is limited, complete the first three problems before attempting the rest.
