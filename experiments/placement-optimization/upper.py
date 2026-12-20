"""Rational upper bounds for the isolated anchored placement experiment."""

from fractions import Fraction as Q
import math


def down(x, bits):
    return Q(math.floor(x*(1<<bits)), 1<<bits)


def up(x, bits):
    return Q(math.ceil(x*(1<<bits)), 1<<bits)


def euclidean_upper(a, b, bits):
    z = ((a[0]-b[0])**2 + (a[1]-b[1])**2) * (1<<(2*bits))
    k = math.isqrt(math.floor(z))
    return Q(k if k*k == z else k+1, 1<<bits)


def hull(points):
    """Exact monotone-chain hull; supports point and segment degeneracy."""
    p = sorted(set(points))
    if len(p) <= 1:
        return p

    def half(order):
        out = []
        for c in order:
            while len(out) >= 2:
                a, b = out[-2:]
                cross = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
                if cross > 0:
                    break
                out.pop()
            out.append(c)
        return out

    return half(p)[:-1] + half(reversed(p))[:-1]


def ln_unit(x, n):
    """ln(x) for 1 <= x <= 2: partial sum plus geometric-tail bound."""
    z = (x-1)/(x+1)
    z2 = z*z
    total, odd = Q(0), z
    for j in range(n):
        total += odd / (2*j+1)
        odd *= z2
    return 2*total, 2*(total + odd/((2*n+1)*(1-z2)))


def log2_bounds(x, bits=32):
    if x < 1:
        raise ValueError("this prototype needs nonnegative logarithms")
    x = Q(x)
    k = x.numerator.bit_length()-x.denominator.bit_length()
    if x < (1<<k):
        k -= 1
    y = x/(1<<k)
    if y == 1:
        return Q(k), Q(k)
    a, b = ln_unit(y, bits)
    c, d = ln_unit(Q(2), bits)
    return down(k+a/d, bits), up(k+b/c, bits)


def exp2_upper(x, bits):
    """An inclusion bound on 2**x for x <= 0, not a floating approximation."""
    if x > 0:
        raise ValueError("expected a nonpositive shifted exponent")
    if x < -bits:
        return Q(1,1<<bits)
    k = math.floor(x)
    fac = Q(1,1<<-k)
    r = x-k
    if not r:
        return fac
    _, ln2 = ln_unit(Q(2),bits)
    # First outward round the natural exponent. The final analytic bound
    # remains valid even when this rounding slightly enlarges it.
    v = up(r*ln2,bits)
    term = total = Q(1)
    for j in range(1,bits+1):
        term = term*v/j
        total += term
    tail = (term*v/(bits+1))/(1-v/(bits+2))
    return up(fac*(total+tail),bits)


def verify_upper(nodes, anchors, coordinates, bits=32):
    """Recompute an upper bound from feasible exact rational coordinates."""
    if not isinstance(bits,int) or not 8 <= bits <= 96:
        raise ValueError("precision must be in [8,96]")
    if not 1 <= len(nodes) <= 64:
        raise ValueError("node budget")
    labels = set(nodes[0].support)
    if not 1 <= len(labels) <= 64 or coordinates.keys()!=labels or not anchors.keys()<=labels:
        raise ValueError("incomplete or extraneous placement")
    if any(type(x) not in (int,Q) for p in coordinates.values() for x in p):
        raise ValueError("expected exact rational placement")
    if any(max(Q(x).numerator.bit_length(),Q(x).denominator.bit_length()) > 256
           for p in coordinates.values() for x in p):
        raise ValueError("coordinate budget")
    if any(coordinates[i]!=p for i,p in anchors.items()):
        raise ValueError("anchor moved")
    placed = {i:tuple(map(Q,p)) for i,p in coordinates.items()}
    if any(len(p)!=2 for p in placed.values()) or len(set(placed.values()))!=len(placed):
        raise ValueError("not a distinct planar placement")
    values = {}
    deltas = {}
    for i in reversed(range(len(nodes))):
        kind,J,edges,d = nodes[i].kind,nodes[i].support,nodes[i].edges,nodes[i].d
        if not J or not set(J)<=labels or len(J)!=len(set(J)) or len(edges)>64:
            raise ValueError("invalid support or edge budget")
        for j,m in edges:
            if not (isinstance(j,int) and i<j<len(nodes) and isinstance(m,int) and 1<=m<=1<<64):
                raise ValueError("invalid topology or edge weight")
            S=set(nodes[j].support)
            if not S<=set(J) or (kind=="block" and S!=set(J)):
                raise ValueError("invalid support topology")
        if kind in ("diag","block") and J not in deltas:
            h=hull([placed[j] for j in J])
            deltas[J]=sum((euclidean_upper(a,b,bits) for a,b in zip(h,h[1:]+h[:1])),Q(0))/2
        if kind=="unit" and not edges:
            val=Q(0)
        elif kind=="diag" and not edges and isinstance(d,int) and 1<=d<=1<<64:
            val=deltas[J]*log2_bounds(d,bits)[1]
        elif kind=="det" and edges:
            val=sum((m*values[j] for j,m in edges),Q(0))
        elif kind=="block" and edges:
            t=deltas[J]
            M=max(values[j] for j,_ in edges)
            if t:
                z=sum((m*exp2_upper((values[j]-M)/t,bits) for j,m in edges),Q(0))
                val=M+t*log2_bounds(z,bits)[1]
            else:
                val=M
        else:
            raise ValueError("invalid node")
        values[i]=up(val,bits)
    return values[0]
