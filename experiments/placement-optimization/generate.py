"""Search and rational proof proposal only; see #98 for the lower checker."""

from dataclasses import replace
from fractions import Fraction as Q
import math

from upper import euclidean_upper, hull


def approx_values(nodes,X):
    h,t,q={},{},{}
    for i in reversed(range(len(nodes))):
        n=nodes[i]
        if n.kind in ("block","diag"):
            p=hull([X[j] for j in n.support])
            t[i]=sum(math.dist(a,b) for a,b in zip(p,p[1:]+p[:1]))/2
        if n.kind=="unit":
            h[i]=0.
        elif n.kind=="diag":
            h[i]=t[i]*math.log2(n.d)
        elif n.kind=="det":
            h[i]=sum(m*h[j] for j,m in n.edges)
        elif n.kind=="block":
            top=max(h[j] for j,_ in n.edges)
            if t[i]:
                z=[m*math.exp2((h[j]-top)/t[i]) for j,m in n.edges]
                h[i]=top+t[i]*math.log2(sum(z))
                q[i]=[x/sum(z) for x in z]
            else:
                h[i]=top
                winners=[k for k,(j,_) in enumerate(n.edges) if h[j]==top]
                q[i]=[int(k in winners)/len(winners) for k in range(len(n.edges))]
        else:
            raise ValueError("invalid operation in trusted research fixture")
    return h[0],q


def propose_placement(nodes,anchors,initial,rounds=22):
    """Undirected heuristic coordinate search; its value is not a bound."""
    trial={i:tuple(map(Q,p)) for i,p in (initial|anchors).items()}
    free=sorted(trial.keys()-anchors.keys())
    score=approx_values(nodes,trial)[0]
    for k in range(rounds):
        step=Q(2,1<<k)
        for _ in range(16):
            moved=False
            for i in free:
                for a in range(2):
                    for sign in (-1,1):
                        z=list(trial[i]); z[a]+=sign*step
                        alt=trial|{i:tuple(z)}
                        if len(set(alt.values()))!=len(alt):
                            continue
                        value=approx_values(nodes,alt)[0]
                        if value < score:
                            trial,score=alt,value
                            moved=True
            if not moved:
                break
    return trial


def round_policy(p,bits):
    """Largest remainder, sum exactly one, independent of certificate validity."""
    den=1<<bits
    # Normalize exact binary approximations before largest remainder.
    p=[Q(x) for x in p]
    h=[x*den/sum(p) for x in p]
    k=[math.floor(x) for x in h]
    for i in sorted(range(len(p)),key=lambda i:(h[i]-k[i],-i),reverse=True)[:den-sum(k)]:
        k[i]+=1
    return tuple(Q(x,den) for x in k)


def arcs(J,X,drift,bits):
    """Choose local force arcs from all coordinate projection crossings."""
    directions={(Q(1),Q(0)),(Q(0),Q(1)),(Q(-1),Q(0))}
    for a,i in enumerate(J):
        for j in J[:a]:
            x,y=X[i][1]-X[j][1],X[j][0]-X[i][0]
            if y<0:
                x,y=-x,-y
            if not x and not y:
                continue
            n=euclidean_upper((0,0),(Q(x),Q(y)),bits+16)
            t=Q(round((Q(y)/(n+abs(x)))*(1<<bits)),1<<bits)
            u=((1-t*t)/(1+t*t),2*t/(1+t*t))
            directions.add((u[0] if x>=0 else -u[0],u[1]))
    endpoints=tuple(sorted(directions,key=lambda p:-p[0]))
    labels=[]
    for a,b in zip(endpoints,endpoints[1:]):
        u=(a[0]+b[0],a[1]+b[1])
        def key(j):
            p=X[j]; v=drift.get(j,(0,0))
            return (p[0]*u[0]+p[1]*u[1],v[0]*u[0]+v[1]*u[1])
        labels.append((max(J,key=key),min(J,key=key)))
    return endpoints,tuple(labels)


def propose_draft(ref,nodes,X,drift=None,pbits=15,abits=16,log_den=256):
    """The search coordinate may collide; it is not used as an upper bound."""
    _,q=approx_values(nodes,X)
    drift={} if drift is None else drift
    result=[]
    for i,n in enumerate(nodes):
        if n.kind=="block":
            p=round_policy(q[i],pbits)
            logs=tuple(ref.rounded_log_below(m/x,log_den) if x else Q(0)
                       for (_,m),x in zip(n.edges,p))
            result.append(ref.Local(p,logs,*arcs(n.support,X,drift,abits)))
        elif n.kind=="diag":
            logs=(ref.rounded_log_below(Q(n.d),log_den),)
            ends,labels=arcs(n.support,X,drift,abits)
            result.append(ref.Local(lower=logs,endpoints=ends,labels=labels))
        else:
            result.append(ref.Local())
    return tuple(result)


def repair(ref,nodes,anchors,draft):
    """Turn a rational draft into a balanced, normalized positive mixture."""
    base, _=ref.exact_force(nodes,draft)
    if all(f==ref.ZERO or j in anchors for j,f in base.items()):
        return ((Q(1),draft),),Q(0)

    canvas=[]
    links={i:[] for i in nodes[0].support}
    for i,n in enumerate(nodes):
        if n.kind=="block":
            p=(Q(1,len(n.edges)),)*len(n.edges)
            logs=tuple(ref.rounded_log_below(m/x) for (_,m),x in zip(n.edges,p))
            canvas.append(ref.Local(p,logs))
            active=sum(m for _,m in n.edges)>1
        elif n.kind=="diag":
            canvas.append(ref.Local(lower=(ref.rounded_log_below(Q(n.d)),)))
            active=n.d>1
        else:
            canvas.append(ref.Local())
            active=False
        if active:
            a,*vs=n.support
            for v in vs:
                links[a].append((v,i)); links[v].append((a,i))
    coeffs=[(Q(1),draft)]
    pending=set(links)
    while pending:
        root=min(pending&anchors.keys()) if pending&anchors.keys() else min(pending)
        parent={root:None}
        order=[root]
        pending.remove(root)
        for w in order:
            for v,i in links[w]:
                if v in pending:
                    parent[v]=(w,i); order.append(v); pending.remove(v)
        r={v: ref.ZERO if v in anchors else base[v] for v in order}
        for v in reversed(order[1:]):
            w,i=parent[v]
            r[w]=ref.add(r[w],r[v])
            for axis,residual in enumerate(r[v]):
                if not residual:
                    continue
                hi,lo=(w,v) if residual>0 else (v,w)
                if axis==0:
                    u,choice=ref.axis_witness(lo,hi)
                else:
                    u,choice=(ref.EAST,ref.WEST),((hi,lo),)
                proof=list(canvas)
                proof[i]=replace(proof[i],endpoints=u,labels=choice)
                proof=tuple(proof)
                force,_=ref.exact_force(nodes,proof)
                cap=abs(force[v][axis])
                if not cap:
                    raise ValueError("unexpected zero transfer capacity")
                coeffs.append((abs(residual)/cap,proof))
        if root not in anchors and r[root]!=ref.ZERO:
            raise ValueError("unbalanced component with no anchor")
    total=sum(w for w,_ in coeffs)
    return tuple((w/total,c) for w,c in coeffs),total-1


def check_lower(ref,nodes,anchors,proof):
    """Only proof and graph enter #98; no floating search or reference X."""
    weights,inputs=zip(*proof)
    forces=[ref.exact_force(nodes,c)[0] for c in inputs]
    return ref.lower(ref.mixture(weights,forces),anchors)


def hard_fixture(ref):
    """Noncollinear four-anchor/two-free, nested blocks and a shared subtree."""
    N=ref.Node
    S=tuple("ABCDEF")
    # Full root adds an independent A-D wire to a nested common-placement
    # block. The inner block appears both directly and inside the second
    # outer child, so treating it as a probability path would miscount.
    nodes=(
        N("det",S,((1,1),(10,1),(13,1),(14,1))),
        N("block",S,((2,2),(3,3))),
        N("det",S,((4,1),(11,1))),
        N("det",S,((4,2),(12,1))),
        N("block",S,((5,1),(6,2))),
        N("det",S,((7,1),(8,1))),
        N("det",S,((9,1),)),
        N("diag",tuple("AB"),d=4),
        N("diag",tuple("BD"),d=2),
        N("diag",tuple("BE"),d=8),
        N("diag",tuple("AD"),d=2),
        N("diag",tuple("CD"),d=8),
        N("diag",tuple("DF"),d=4),
        N("diag",tuple("BC"),d=4),
        N("diag",tuple("BF"),d=4),
    )
    anchors={"A":(0,0),"C":(8,0),"E":(1,7),"F":(9,7)}
    X=propose_placement(nodes,anchors,{"B":(3,3),"D":(6,4)})
    return nodes,anchors,X
