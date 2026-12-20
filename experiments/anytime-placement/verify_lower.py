"""Independent exact verifier for refined lower packets; never calls search."""

from fractions import Fraction as Q
from functools import lru_cache


class ProofRejected(ValueError):
    """The packet did not establish its claimed rational lower bound."""


def checked(x, bits=16384):
    if type(x) not in (int,Q):
        raise ProofRejected("non-rational proof arithmetic")
    q=Q(x)
    if max(q.numerator.bit_length(),q.denominator.bit_length())>bits:
        raise ProofRejected("rational arithmetic budget")
    return q


@lru_cache(maxsize=256)
def ln2_ceiling(n):
    z=Q(1,3)
    return 2*sum((z**(2*j+1)/(2*j+1) for j in range(n)),Q(0)) + 2*z**(2*n+1)/((2*n+1)*(1-z*z))


def verify_log(arg, candidate):
    """Compare arg against an analytic upper bound on 2**candidate."""
    arg, candidate=checked(arg,1024),checked(candidate,1024)
    if arg<1 or candidate<0:
        raise ProofRejected("log proof domain")
    k=candidate.numerator//candidate.denominator
    if k>512:
        raise ProofRejected("integral exponent budget")
    x=candidate-k
    target=arg/(1<<k)
    if not x:
        if target<1:
            raise ProofRejected("invalid integral log")
        return candidate
    for n in (12,24,48,96):
        v=x*ln2_ceiling(n)
        # Dyadic upward rounding limits Taylor denominator growth.
        grid=1<<(2*n)
        vg=v*grid
        v=Q(-(-vg.numerator//vg.denominator),grid)
        term=total=Q(1)
        for j in range(1,n+1):
            term=term*v/j
            total+=term
        upper=total+term*v/(n+1)/(1-v/(n+2))
        if upper<=target:
            return candidate
    raise ProofRejected("log bound invalid or unresolved within series budget")


def arc_forces(sites,endpoints,labels):
    sites=set(sites)
    zero={j:(Q(0),Q(0)) for j in sites}
    if not endpoints and not labels:
        return zero
    if not 1<=len(labels)<=128 or len(endpoints)!=len(labels)+1:
        raise ProofRejected("arc count or shape")
    ends=[tuple(checked(x,1024) for x in p) for p in endpoints]
    if ends[0]!=(1,0) or ends[-1]!=(-1,0):
        raise ProofRejected("arc endpoints")
    for x,y in ends:
        if y<0 or x*x+y*y!=1:
            raise ProofRejected("non-unit angle")
    for (x,y),(xx,yy),(a,b) in zip(ends,ends[1:],labels):
        if x<=xx or a not in sites or b not in sites:
            raise ProofRejected("arc order or label")
        e=((yy-y)/2,(x-xx)/2)
        for j,sign in ((a,1),(b,-1)):
            zero[j]=tuple(checked(z+sign*t) for z,t in zip(zero[j],e))
    return zero


def component(nodes,proof):
    """Return exact force, reaches, and named rational support coefficients."""
    if not 1<=len(nodes)==len(proof)<=64:
        raise ProofRejected("node budget or missing entries")
    root=set(nodes[0].support)
    if not 1<=len(root)<=64:
        raise ProofRejected("site budget")
    reach=[Q(1)]+[Q(0)]*(len(nodes)-1)
    g={j:(Q(0),Q(0)) for j in root}
    audit=[]
    for i,(n,r) in enumerate(zip(nodes,proof)):
        s=set(n.support)
        if not s or len(s)!=len(n.support) or not s<=root or len(n.edges)>64:
            raise ProofRejected("support/edge shape")
        for j,w in n.edges:
            if type(j) is not int or not i<j<len(nodes) or type(w) is not int or not 1<=w<1<<128:
                raise ProofRejected("not a supported DAG")
            child=set(nodes[j].support)
            if not child<=s or (n.kind=="block" and child!=s):
                raise ProofRejected("support edge mismatch")
        if n.kind in ("det","unit"):
            if r.q or r.lower or r.endpoints or r.labels or bool(n.edges)!=(n.kind=="det"):
                raise ProofRejected("invalid deterministic node")
            for j,w in n.edges:
                reach[j]=checked(reach[j]+w*reach[i])
            continue
        if n.kind=="diag":
            if n.edges or r.q or len(r.lower)!=1 or type(n.d) is not int or not 1<=n.d<1<<128:
                raise ProofRejected("invalid diagonal")
            coef=checked(reach[i]*verify_log(n.d,r.lower[0]))
        elif n.kind=="block":
            if not n.edges or len(n.edges)!=len(r.q) or len(r.q)!=len(r.lower):
                raise ProofRejected("wrong probability arity")
            q=[checked(x,1024) for x in r.q]
            if any(x<0 for x in q) or sum(q)!=1:
                raise ProofRejected("nonprobability policy")
            coef=Q(0)
            for x,(j,m),l in zip(q,n.edges,r.lower):
                if not x:
                    if l!=0:
                        raise ProofRejected("zero-probability entry")
                    continue
                rx=checked(reach[i]*x)
                coef=checked(coef+rx*verify_log(m/x,l))
                reach[j]=checked(reach[j]+rx)
        else:
            raise ProofRejected("unknown operation")
        f=arc_forces(s,r.endpoints,r.labels)
        audit.append((i,coef,f))
        for j in s:
            g[j]=tuple(checked(z+coef*y) for z,y in zip(g[j],f[j]))
    return g,tuple(reach),tuple(audit)


def lower(nodes,anchors,proofs):
    if not 1<=len(proofs)<=128:
        raise ProofRejected("mixture budget")
    root=set(nodes[0].support)
    if not anchors.keys()<=root:
        raise ProofRejected("unknown anchor label")
    if any(len(p)!=2 for p in anchors.values()):
        raise ProofRejected("nonplanar anchor")
    for p in anchors.values():
        for x in p:
            checked(x,1024)
    if len(set(anchors.values()))!=len(anchors):
        raise ProofRejected("colliding anchors")
    weights=[checked(w,8192) for w,_ in proofs]
    if any(w<0 for w in weights) or sum(weights)!=1:
        raise ProofRejected("mixture weights")
    total={j:(Q(0),Q(0)) for j in root}
    for w,(_,c) in zip(weights,proofs):
        f,_,_=component(nodes,c)
        for j in root:
            total[j]=tuple(checked(x+w*y) for x,y in zip(total[j],f[j]))
    if any(any(total[j]) for j in root-anchors.keys()):
        raise ProofRejected("unbalanced at free sites")
    return checked(sum((x*a+y*b for j,(a,b) in anchors.items()
                        for x,y in (total[j],)),Q(0)))
