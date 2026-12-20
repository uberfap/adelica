# Higher-degree pivot safety: field-dependent follow-up

Experimental notes for PR #125 / issue #120. This does not change the alpha.1 solver in PR #128.

## Verified criterion

For pivot row degree d≥2 and pivot column degree k+1 with k≥1, let O count overlapping targets, Z count canceled overlaps, and ΔC count the new connected components. Then Δβ=(d−2)(k−1)−O−Z+ΔC and ΔC≤Z. Equality with the upper bound occurs iff every canceled edge is a bridge at deletion. Deleting a nonbridge drops β by one; deleting a bridge only increases C.

Over Q and F₃, O≥(d−2)(k−1) is necessary and sufficient for **all** assignments on a fixed support. Choose all pivot row/column entries 1 and every overlapping target 2. Every overlap survives as 1, so Z=ΔC=0 and the upper bound is attained. More generally, over either field every prescribed subset of overlaps can be made the canceled set by choosing those entries 1 and the others 2. On this fixed support, no cancellations give the largest possible Δβ and all cancellations the smallest, since deleting edges from the common pre-cancellation graph cannot increase β.

Over F₂, all O overlaps must cancel. The exact support criterion is (d−2)(k−1)−2O+ΔC≤0. For a graph-only local computation of ΔC, remove the pivot row and column, keep the unaffected edges and insert the nonoverlap target edges. Count residual components touching the surviving pivot neighbors, subtract one, and ignore other components. Equivalently, contract unaffected connectivity first and check connectivity with the nonoverlap target edges. The cheaper bound ΔC≤min(O,k+d−2) can be conservative.

## Corrected examples

- Separating 4×3 example: A(a) has rows (1,1,1), (1,a,0), (1,0,0), (1,0,0). Pivot upper left. For a=2 over Q or F₃, E:7→6, β:1→2, ΔE=−1 and Δβ=+1. For a=1 over F₂ or Q, E:7→5, β:1→1, ΔE=−2 and Δβ=0. Rank is **3 in all four cases**: the leading 3×3 minor is −a. The smallest purpose of the example is to distinguish field-specific graph safety, not a rank change.
- All-ones-on-edges cube Q₃: represent its biadjacency as J−I. Over Q the full matrix has determinant −3 and rank **4**. Any graph-edge pivot has O=2 and Z=2. For pivot (row 0, column 1), the residual rows are (1,1,1), (1,−1,0), (1,0,−1); it remains connected and E:12→7, β:5→2. With the no-cancellation assignment instead, E becomes 9 and β becomes 4. These are different coefficient assignments to the same support.
- Heawood's all-ones biadjacency, the Fano incidence matrix, has rational rank 7 because AAᵀ=2I+J is invertible. No cubic edge lies on a 4-cycle, so every pivot increases β by one despite losing one edge.

The absolute claim of a quadratic lower bound for uncapped safe degree-three scheduling is **not proved** by the reply. A crude O(E₀²) target-update upper bound follows for fixed degree ≤3 from at least two edges lost at each β-safe pivot under the overlap test; each can cost O(E₀) targets. A fixed side cap gives O(k_max V₀) target updates, excluding discovery and deferred scheduling. Do not equate either bound with measured speed.

## Certificate caveat

Verifier must check the caller's expected dimensions, field and matrix. It may bind to original integer data or to the field-reduced matrix, according to the declared equivalence. If policy requires that all certificates issued for a different matrix be rejected (even a witness independently valid for both), include an exact canonical matrix identity; merely replaying a mathematical witness on the expected matrix guarantees its rank, not historical certificate provenance. A partial certificate requires a committed prefix followed by an independently bounded residual. For rank-zero residuals, the empty rank-factor witness still requires checking every live entry is zero.

Independent computation checked residual edges, connected components, cycle rank and the relevant integer determinants for the 4×3 and cube fixtures. No degree-three implementation or performance was validated.
