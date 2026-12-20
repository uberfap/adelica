# Follow-up: repaired cycles, certificates and higher-degree pivots

Reviewed Gemini's follow-up for adelica PR #125 / issue #120. This is research only.

## Evidence and limits

A targeted Python transcription of the repaired Q cycle path passed 12 checks (both traversal orientations). These cover odd-cycle cancellation, nontrivial fractional cancellation, the equal-residue unequal-product case, proved product overflow, conservative refusal, and the 2×2 determinant-8 example. This was not an execution of Gemini's entire new CLI. The earlier 59,049 comparison result applies to the older archived prototype.

The latest fixture runner's first F₂ case cannot pass as written: [[1,2],[1,1]] reduces to [[1,0],[1,1]], with exact rank 2 and no simple cycle. [[2,1],[6,3]] loses both edges of one column in F₂ and both edges of one row in F₃; neither live graph is a cycle. The 2×2 determinant-8 test also expects a stored-bit failure in a path that now takes the cycle shortcut with a distinct product cap: use direct fallback or invoke a designated pivot primitive if testing the stored-bit failure.

The Schur certificate identities are valid. The verifier takes the matrix from the untrusted certificate instead of taking the caller's expected matrix separately. It establishes a rank for the embedded matrix, not necessarily the requested matrix. The emitter also consumes a triples iterator once to parse and again to embed it. Add generator-input parity and substitute-another-valid-certificate tests. Verification needs independent caps for input admission, cycle work, and rational intermediates, not merely a counter for selected operations. And the current dispatcher recomputes live-edge statistics after every successful two-pivot, so the off-axis work theorem is not a bound for that implementation.

## Higher-degree extension

Let a pivot row have d≥2 nonzero entries, with pivot column c of degree k+1 and k≥1. Let O be the number of already present entries among the k(d−1) target updates, and Z the number of those overlaps that cancel. After eliminating the row and column, the change in live edge count is

    ΔE = (d−2)k − d − O − Z.

Before cancellation, the k surviving rows adjacent to c are incident to all d−1 surviving pivot-row columns (through old or new entries). This complete bipartite subgraph replaces the removed connection and preserves the component. Deleting the Z cancelled edges raises the component count by at most Z. With ΔV=−2 before dropping any isolates, one obtains

    Δβ = (d−2)(k−1) − O − Z + ΔC ≤ (d−2)(k−1) − O.

Thus the support-only test O ≥ (d−2)(k−1) suffices for β nonincrease. For d=3 this is Gemini's O≥k−1 condition. Count isolates consistently, or discard them from both V and C. A leaf must be handled separately. This test controls β, not runtime or rational coefficient growth. In particular it does not by itself give a smaller irreducible core or preserve the degree-two amortized proof.

Small counterexample to “lower edge count implies lower β”: pivot on the upper-left entry of [[1,1,1],[1,0,0],[1,0,0]]. The remainder is a full 2×2 with all entries −1 (or 1 in F₂). Edges drop 5→4, but β rises 0→1. This example has leaves; the cubic girth-six example in the reply is relevant when leaves are unavailable.

A direct support/elimination check over every binary 3×4 matrix checked 5,376 applicable first-row pivots with d≥2 and k≥1; the inequality held in all cases. These checks do not substitute for the proof.

## Reproduction

The following Python code checks the claims above. The Q code is a targeted transcription, not the complete submitted program.

```python
from fractions import Fraction as F
from itertools import product
from math import prod

# Q portion of Gemini's repaired cycle kernel, transcribed with its comparisons.
def repaired_cycle_q(A, reverse=False, cap=4096):
    n=len(A)
    R={i:{j:F(v) for j,v in enumerate(row) if v} for i,row in enumerate(A)}
    C={j:{i:R[i][j] for i in R if j in R[i]} for j in range(n)}
    if any(len(d)!=2 for d in [*R.values(),*C.values()]): return 'INVALID_CYCLE',None
    r0=0; c0=sorted(R[r0])[int(reverse)]
    r,c=r0,c0; sr=set(); sc=set(); a=[]; b=[]
    for _ in range(n):
        if r in sr or c in sc: return 'INVALID_CYCLE',None
        sr.add(r); sc.add(c)
        d=next(x for x in R[r] if x!=c)
        a.append(R[r][c]); b.append(R[r][d])
        r,c=next(i for i in C[d] if i!=r),d
    if (r,c)!=(r0,c0) or len(sr)!=n or len(sc)!=n: return 'INVALID_CYCLE',None
    fa=[x.numerator for x in a]+[x.denominator for x in b]
    fb=[x.numerator for x in b]+[x.denominator for x in a]
    sf=(-1)**n
    sa=prod(-1 if x<0 else 1 for x in fa)
    sb=sf*prod(-1 if x<0 else 1 for x in fb)
    if sa!=sb: return 'RANK',n
    mags=[[abs(x) for x in f if abs(x)>1] for f in (fa,fb)]
    la,lb=[sum(x.bit_length()-1 for x in m) for m in mags]
    ha,hb=[sum(x.bit_length() for x in m) if m else 1 for m in mags]
    if ha<=lb or hb<=la: return 'RANK',n
    for p in (1000000007,1000000009):
        ma=1; mb=sf%p
        for x in fa: ma=ma*(x%p)%p
        for x in fb: mb=mb*(x%p)%p
        if ma!=mb: return 'RANK',n
    if max(la,lb)+1>cap: return 'LIMIT','PRODUCT_OVERFLOW_PROVED'
    if max(ha,hb)>cap: return 'LIMIT','PRODUCT_BUDGET_CONSERVATIVE'
    return 'RANK',n-1 if prod(fa)==sf*prod(fb) else n

p=1000000007*1000000009
cases=[
    ([[1,-1,0],[0,1,1],[1,0,1]],4096,('RANK',2)),
    ([[F(2,3),F(-1,3),0],[0,F(5,7),F(11,7)],[1,0,F(11,10)]],4096,('RANK',2)),
    ([[3*p+1,4*p+1],[1,1]],62,('RANK',2)),
    ([[3*p+1,4*p+1],[1,1]],61,('LIMIT','PRODUCT_OVERFLOW_PROVED')),
    ([[4,16],[1,4]],5,('LIMIT','PRODUCT_BUDGET_CONSERVATIVE')),
    ([[1,1],[-1,7]],4096,('RANK',2)),
]
for A,cap,expected in cases:
    for rev in (False,True):
        assert repaired_cycle_q(A,rev,cap)==expected,(A,rev)
print('12 targeted Q cycle checks passed (both orientations)')
for A,m in [([[1,2],[1,1]],2),([[2,1],[6,3]],2),([[2,1],[6,3]],3)]:
    A=[[x%m for x in row] for row in A]
    assert repaired_cycle_q(A)[0]=='INVALID_CYCLE'
    print('field-live shape invalidates cycle fixture:',m,A)

def beta(A):
    edges={(('R',r),('C',c)) for r,row in enumerate(A) for c,v in enumerate(row) if v}
    adj={}
    for x,y in edges:
        adj.setdefault(x,set()).add(y);adj.setdefault(y,set()).add(x)
    unseen=set(adj); comps=0
    while unseen:
        todo=[unseen.pop()]; comps+=1
        while todo:
            new=adj[todo.pop()]&unseen
            todo.extend(new);unseen-=new
    return len(edges)-len(adj)+comps

checks=0
for data in product((0,1),repeat=12):
    A=[data[:4],data[4:8],data[8:]]
    d=sum(A[0])
    if d<2: continue
    for c in range(4):
        if not A[0][c]: continue
        k=sum(row[c] for row in A[1:])
        if not k: continue
        O=sum(A[i][c]*A[i][j]*A[0][j] for i in (1,2) for j in range(4) if j!=c)
        B=[[(A[i][j]+A[i][c]*A[0][j])%2 for j in range(4) if j!=c] for i in (1,2)]
        assert beta(B)-beta(A)<=(d-2)*(k-1)-O
        checks+=1
print(checks,'F2 degree-general inequality checks passed')
A=[[1,1,1],[1,0,0],[1,0,0]]
B=[[1,1],[1,1]]
assert (beta(A),beta(B))==(0,1)
print('3x3 counterexample:',sum(map(sum,A)),sum(map(sum,B)),beta(A),beta(B))

```
