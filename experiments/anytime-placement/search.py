"""An untrusted smooth Newton proposal path, never a proof checker."""

from fractions import Fraction as Q
import math

from generate import approx_values
from upper import hull


def smooth_gradient(nodes,X,free):
    """Chosen hull-vertex size derivatives, valid away from nonsmooth events."""
    _, policy=approx_values(nodes,X)
    val={j:[0.,0.] for j in X}
    reach=[1.]+[0.]*(len(nodes)-1)
    for i,n in enumerate(nodes):
        lam=reach[i]
        if n.kind=="det":
            for j,m in n.edges:
                reach[j]+=lam*m
            continue
        if n.kind=="unit":
            continue
        if n.kind=="diag":
            coeff=lam*math.log2(n.d)
        else:
            q=policy[i]
            coeff=lam*sum(x*math.log2(m/x) for (_,m),x in zip(n.edges,q) if x)
            for (j,m),x in zip(n.edges,q):
                reach[j]+=lam*x
        p=hull([X[j] for j in n.support])
        inv={X[j]:j for j in n.support}
        for a,b in zip(p,p[1:]+p[:1]):
            u=(b[0]-a[0],b[1]-a[1])
            z=math.hypot(*u)
            if z:
                for k in range(2):
                    g=coeff*u[k]/(2*z)
                    val[inv[a]][k]-=g
                    val[inv[b]][k]+=g
    return [v for j in free for v in val[j]]


def linear_solve(A,b):
    n=len(b)
    rows=[list(r)+[v] for r,v in zip(A,b)]
    for k in range(n):
        best=max(range(k,n),key=lambda j:abs(rows[j][k]))
        rows[k],rows[best]=rows[best],rows[k]
        v=rows[k][k]
        if abs(v)<1e-12:
            raise ValueError("singular proposed model")
        rows[k]=[x/v for x in rows[k]]
        for j in range(n):
            if j==k:
                continue
            v=rows[j][k]
            rows[j]=[x-v*y for x,y in zip(rows[j],rows[k])]
    return [r[-1] for r in rows]


def refine(nodes,anchors,X,iterations):
    if not 0<=iterations<=16:
        raise ValueError("Newton step budget")
    labels=sorted(X.keys()-anchors.keys())
    if not labels:
        return X
    z=[float(v) for j in labels for v in X[j]]

    def place(a):
        return {j:(a[2*k],a[2*k+1]) for k,j in enumerate(labels)}|anchors

    def g(a):
        return smooth_gradient(nodes,place(a),labels)

    for _ in range(iterations):
        prev=g(z)
        if max(map(abs,prev))<=1e-15:
            break
        cols=[]
        for j in range(len(z)):
            h=math.ldexp(max(1.,abs(z[j])),-15)
            a,b=z[:],z[:]
            a[j]+=h
            b[j]-=h
            cols.append([(x-y)/(2*h) for x,y in zip(g(a),g(b))])
        try:
            d=linear_solve(list(zip(*cols)),[-x for x in prev])
        except ValueError:
            break
        improvement=False
        for k in range(12):
            q=[v+math.ldexp(s,-k) for v,s in zip(z,d)]
            y=place(q)
            if len(set(y.values()))!=len(y):
                continue
            # Near the solution machine-height rounding loses decrease
            # before stationarity does; this is only a gradient heuristic.
            if max(map(abs,g(q)))<max(map(abs,prev)):
                z=q
                improvement=True
                break
        if not improvement:
            break
    return {j:tuple(map(Q,y)) for j,y in place(z).items()}
