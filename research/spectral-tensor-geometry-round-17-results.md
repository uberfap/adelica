# Spectral Tensor Geometry round 17: microscopic rigidity for unrestricted κ near-minimizers

[Archived Gemini reply](gemini-round-17-reply.md) · [Round 16 patch-radius proof](spectral-tensor-geometry-round-16-results.md) · [Round 9 sharp asymptotic](spectral-tensor-geometry-round-9-results.md) · [Next bundled prompt](gemini-round-18-prompt.md)

## Audit

The \(K=o(d^{-1/p})\) estimate in the reply is consistent with the elementary \(L^p\) counting estimate. For fixed \(p>2\), the round 16 version \(K^{3-2/p}d\to0\) is at least as strong, since \(p-(3-2/p)=(p-1)(p-2)/p>0\). Both reach every power below \(1/2\), not the endpoint. If using only dyadic estimates, a non-dyadic layer can use the next larger **physical** disk (with a final dyadic cap), then reset its interpolation by geometric rigidity; merely checking completed dyadic meshes does not construct the intervening layers.

The proposed endpoint-closure gap repeats the objection resolved in rounds 9–10. Witness pairs locate the pieces, not their short cuts. Their endpoints are not added; the compact bound applies directly to the retained sites, and the band width causes no loss. The essential-shadow step is the density-one representative lemma from round 11. Disk stability is a separate question, unnecessary for the microscopic conclusion below.

The perforated disk test illustrates an area deficit within a known containing disk. Appending a radial segment illustrates how raw shadow can depend on a null modification; it is not an example of a density-one set whose own closure gains that segment, since the density-one representative in that example is the open disk.

## A uniform compact near-equality lemma

Let \(C_*=\sqrt{\pi\sqrt3/2}\) and \(P_0=2/\sqrt3\). Take a sequence in the separated compact class of round 8, with \(m\to\infty\), finite containing radius \(O(\sqrt m)\) after normalization by its spacing lower bound, and
\[
\limsup\kappa/\sqrt m\le C_*+u
\]
for a fixed small \(u>0\). Pass to the marked weak limits of that proof. With site density \(\rho\) of mass one and effective threshold \(a\), put \(g=1/a\) and \(\chi_t=\mathbf1_{\{a<t\}}\). Then \(g=\int\chi_t\,dt/t^2,\ \rho\le P_0 g^2\), and
\[
A:=\int\|\chi_t\|_2\,dt/t^2\le (C_*+u)/\sqrt\pi,\qquad
\|g\|_2\ge 1/\sqrt{P_0}.
\]
Thus \(A-\|g\|_2=O(u)\). For \(v=g/\|g\|_2\) the exact identity
\[
\int \|\chi_t\|_2\,\big\|\chi_t/\|\chi_t\|_2-v\big\|_2^2\,dt/t^2
=2(A-\|g\|_2)
\]
holds, omitting the zero indicators. Since \(A\) is bounded below, choose a positive-area level set \(E\) with \(\|g-c\mathbf1_E\|_2^2=O(u)\), where \(c=\|g\|_2/\sqrt{|E|}>0\). In particular \(\|g^2-c^2\mathbf1_E\|_1=O(\sqrt u)\), and \(\|\rho-P_0c^2\mathbf1_E\|_1=O(\sqrt u)\) by the pointwise upper bound and \(P_0\|g\|_2^2\le1+O(u)\).

Choose \(0<\tau<1/4\) and a rational \(h\) between \((1-2\tau)/c\) and \((1-\tau)/c\). On \(\{q_h>0\}\) one has \(a\le h\), so there \(g\ge1/h\). Therefore the area of \(E\cap\{q_h>0\}\) is \(O(u/(c^2\tau^2))\). On \(V=E\cap\{q_h=0\}\) we have
\[
\int_V\rho\ge1-O(\sqrt u+u/\tau^2),\qquad
P_0|V|/h^2\le1+O(u+\tau).
\]
Constants in these estimates do not depend on the containing disk or the value of \(c\).

Delete every endpoint of every original pair of length at most \(h\), leaving an \(h\)-separated set. The limiting survivor density \(\rho'\) agrees with \(\rho\) a.e. on \(V\): the counting measure of all deleted endpoints is dominated by the sum of the two endpoint measures of these pairs, both tending to \(q_h\,dx\) since the offsets are bounded and the spatial rescaling diverges. Hence the removed fraction is \(O(\sqrt u+u/\tau^2)\); no bound on multiplicity of short pairs is needed to conclude this.

For fixed small \(\epsilon_0>0\), let \(\beta\) be a limiting site density of the **surviving** sites with fewer than six surviving neighbors within \(h(1+\epsilon_0)\). Applying the round 13 cap penalty to survivors in each physical disk, and passing to scaled local area inequalities, yields a.e.
\[
(\sqrt3/2)h^2\rho' + b(\epsilon_0)h^2\beta\le1,
\]
where \(b(\epsilon_0)>0\) is the isolated-star penalty for fewer than six neighbors. Indeed restricting to a disk can only make such stars worse, and all truncated cells based in that disk fit into its \(O(h)\)-thickening. On \(V\) insert \(\rho'=\rho\) and integrate; outside \(V\), \(\beta\le\rho'\le\rho\). The total defective fraction consequently satisfies
\[
\int\beta=O_{\epsilon_0}(\tau+\sqrt u+u/\tau^2).
\]
Taking \(\tau=u^{1/4}\) makes this tend to zero uniformly in the compact class constants. At separation \(h\), each defective site can spoil only \(O(K^2)\) roots within \(K+1\) \((1+\epsilon_0)\)-steps. Given fixed \(K\) and positional tolerance, choose \(\epsilon_0\) small using round 14, then choose \(u\) small. Thus almost every surviving root has the prescribed triangular patch to the prescribed accuracy. These are limit estimates with uniform loss moduli for fixed tests, not finite-size convergence rates.

## Unrestricted qualitative transfer

**Theorem.** For any sequence \(X_n\) of \(n\) distinct sites with \(\kappa(X_n)/\sqrt n\to C_*\), there exist subsets \(Y_n\subset X_n\) of size \(n-o(n)\) and scales \(s_n>0\) such that \(Y_n/s_n\) is 1-separated, and around all but \(o(n)\) of its sites there are rooted triangular patches of radius tending to infinity with positional error tending to zero, up to a freely chosen rotation at each root. This is a local statement after deletion, not a common orientation or disk-shape statement.

Fix a patch radius, positional tolerance, and an allowed exceptional fraction. On any subsequence apply round 9 with a sufficiently small fixed pruning tolerance \(\epsilon\), then round 10's concentration inequality on the further subsequence. It gives a separated compact piece with limiting fraction at least \((1-2\epsilon)^2\); by monotonicity its own \(\kappa/\sqrt{|S|}\) has limsup at most \(C_* /(1-2\epsilon)=C_*+O(\epsilon)\). Scale by its group spacing and apply the compact near-equality lemma above, with \(u=O(\epsilon)\), then scale by its cutoff \(h\). For sufficiently small fixed \(\epsilon\) the discarded sites and bad roots are below the allowed fraction. Constants in the compact near-equality loss are independent of the extraction's fixed containing-radius bound. This verifies the prescribed finite test on a further subsequence of every subsequence, so it holds eventually (otherwise apply the same proof to counterexamples to that test). Diagonalize over integer radii, inverse-integer positional tolerances and exceptional fractions to choose \(Y_n,s_n\) once per \(n\). The conclusion uses neither disk equality nor compact approximation of a Borel mean-shadow extremizer. A quantitative rate in terms of the original excess \(\kappa/\sqrt n-C_*\) alone is not supplied by the subsequence extraction and the marked weak-limit steps.
