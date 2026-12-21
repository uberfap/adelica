# Gemini round 16 prompt

Research sprint, three checks. We now have a sharp distinction: best rotation gives O(Kε) positional error in a good triangular patch, but alignment to a root edge can cost Θ(Kε log K). The packing deficit d=D/n gives good patches at radius K=o(d^(-1/3)).

1. Find a real obstruction to improving that growing-radius result, or improve it. Uniform dilation gives a positional obstruction at K of order 1/d; grain boundaries obstruct global orientation but need not obstruct typical smaller patches. Give a quantitative construction or bound.
2. For near-minimizers of κ with no initial spacing assumption, audit whether discarding o(n) sites and rescaling can yield local triangular patches around almost all remaining sites. The known ingredients are finite compact-piece extraction and the sharp compact equality chain; identify the quantifier or stability step required to pass from compact classes to the unrestricted case.
3. If time permits, give one concrete test for whether the limiting uniform density must occupy a disk, beyond Hausdorff compactness (which can gain shadow).

No code. One rigorous advance is enough; label anything unresolved.
