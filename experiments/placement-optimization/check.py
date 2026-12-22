"""Exercise proposals through the independently versioned #98 lower checker."""

import argparse
from fractions import Fraction as Q
import importlib.util
import json
import sys
import time

from decimal import Decimal as D, localcontext
from random import Random

from generate import check_lower, hard_fixture, propose_draft, propose_placement, repair
from upper import exp2_upper, log2_bounds, verify_upper


def load_ref(path):
    spec=importlib.util.spec_from_file_location("anchored_reference",path)
    ref=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=ref
    spec.loader.exec_module(ref)
    return ref


def classic(ref,collide):
    nodes,_=ref.fixture(collision=collide)
    a=ref.ANCHORS
    if collide:
        X=a|{"B": a["C"]}
        assert_raises(lambda:verify_upper(nodes,a,X),"distinct")
        proposal=propose_draft(ref,nodes,X,{"B": (-1,0)})
        target=16
    else:
        X=propose_placement(nodes,a,{"B": (2,1)})
        proposal=propose_draft(ref,nodes,X)
        target=22
    proof,extra=repair(ref,nodes,a,proposal)
    lo=check_lower(ref,nodes,a,proof)
    assert lo==target and extra==0
    if collide:
        ups=[verify_upper(nodes,a,a|{"B": (Q(8)-Q(1,1<<k),Q(0))},44)
             for k in (3,6,9,12)]
        assert all(x>y>lo for x,y in zip(ups,ups[1:]))
        X=a|{"B": (Q(8)-Q(1,1<<12),Q(0))}
        hi=ups[-1]
    else:
        hi=verify_upper(nodes,a,X,44)
        assert hi==lo
    return lo,hi,nodes,a,X,proof


def assert_raises(f,fragment):
    try:
        f()
    except ValueError as e:
        assert fragment in str(e)
    else:
        raise AssertionError("expected rejection")


def harder(ref):
    nodes,a,X=hard_fixture(ref)
    proposal=propose_draft(ref,nodes,X)
    assert_raises(lambda: check_lower(ref,nodes,a,((1,proposal),)),"not balanced")
    proof,extra=repair(ref,nodes,a,proposal)
    lo=check_lower(ref,nodes,a,proof)
    hi=verify_upper(nodes,a,X,36)
    assert Q(0)<extra
    assert 0<hi-lo<Q(2), (float(lo),float(hi))
    assert_raises(lambda:verify_upper(nodes,a,X|{"A":(0,1)}),"anchor moved")
    return lo,hi,nodes,a,X,proof


def pair(x):
    return [Q(x).numerator,Q(x).denominator]


def save_packet(nodes,anchors,X,proof):
    def local(c):
        return {"q": [pair(x) for x in c.q],
                "lower": [pair(x) for x in c.lower],
                "ends": [[pair(x) for x in u] for u in c.endpoints],
                "labels": c.labels}
    return {"nodes": [vars(n) for n in nodes],
            "anchors": {j:[pair(x) for x in p] for j,p in anchors.items()},
            "placement": {j:[pair(x) for x in p] for j,p in X.items()},
            "lower": [[pair(w),[local(c) for c in cs]] for w,cs in proof]}


def read_packet(ref,d,bits):
    nodes=tuple(ref.Node(n["kind"],tuple(n["support"]),tuple(map(tuple,n["edges"])),n["d"])
                for n in d["nodes"])
    a={j: tuple(Q(*x) for x in p) for j,p in d["anchors"].items()}
    X={j: tuple(Q(*x) for x in p) for j,p in d["placement"].items()}
    proof=tuple((Q(*w),tuple(ref.Local(tuple(Q(*x) for x in cs["q"]),
                                  tuple(Q(*x) for x in cs["lower"]),
                                  tuple(tuple(Q(*x) for x in u) for u in cs["ends"]),
                                  tuple(map(tuple,cs["labels"]))) for cs in group))
                for w,group in d["lower"])
    return check_lower(ref,nodes,a,proof),verify_upper(nodes,a,X,bits)


def independent_controls(ref):
    """Fixed-seed numerical challenges; proofs do not use Decimal."""
    rand=Random(47107)
    def as_dec(q):
        q=Q(q)
        return D(q.numerator)/D(q.denominator)
    with localcontext() as ctx:
        ctx.prec=80
        ln2=D(2).ln()
        for _ in range(72):
            t=Q(rand.randrange(1,1<<20),rand.randrange(1,1<<20))
            if t<1:
                t=1/t
            l,u=log2_bounds(t,36)
            v=as_dec(t).ln()/ln2
            assert as_dec(l)<=v<=as_dec(u)
            x=-Q(rand.randrange(1,20000),rand.randrange(1,400))
            assert (ln2*as_dec(x)).exp()<=as_dec(exp2_upper(x,36))
        for mode in (False,True):
            n,_=ref.fixture(collision=mode)
            a=ref.ANCHORS
            for _ in range(12):
                x,y=Q(rand.randrange(-80,112),16),Q(rand.randrange(1,81),16)
                X=a|{"B":(x,y)}
                aa=(as_dec(x)**2+as_dec(y)**2).sqrt()
                bb=(as_dec(8-x)**2+as_dec(y)**2).sqrt()
                scale=(8+aa+bb)/2
                if mode:
                    z=(ln2*aa/scale).exp()+2*(ln2*bb/scale).exp()
                else:
                    z=3*(ln2*aa/scale).exp()+(ln2*3*bb/scale).exp()
                v=scale*z.ln()/ln2
                u=as_dec(verify_upper(n,a,X,36))
                assert v<=u and u-v < D("1e-7")


def fmt_out(x,upper):
    scale=10**12
    from math import ceil,floor
    n=(ceil if upper else floor)(x*scale)
    return f"{n//scale}.{n%scale:012d}"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",required=True)
    parser.add_argument("--json",choices=["attained","collision","hard"])
    parser.add_argument("--verify",action="store_true",help="read a trusted proof packet on stdin")
    parser.add_argument("--bits",type=int,default=44)
    args=parser.parse_args()
    ref=load_ref(args.reference)
    if args.verify:
        lo,hi=read_packet(ref,json.load(sys.stdin),args.bits)
        print(fmt_out(lo,False),fmt_out(hi,True))
        return
    cases={"attained": (lambda: classic(ref,False),44),
           "collision": (lambda: classic(ref,True),44),
           "hard": (lambda: harder(ref),36)}
    if args.json:
        _,_,nodes,a,X,proof=cases[args.json][0]()
        json.dump(save_packet(nodes,a,X,proof),sys.stdout)
        return
    independent_controls(ref)
    print("Independent 80-digit controls: 144 function bounds and 24 planar upper bounds")
    for name,(make,bits) in cases.items():
        t=time.perf_counter()
        lo,hi,nodes,a,X,proof=make()
        assert (lo,hi)==read_packet(ref,json.loads(json.dumps(save_packet(nodes,a,X,proof))),bits)
        print(f"{name}: [{fmt_out(lo,False)}, {fmt_out(hi,True)}] "
              f"from {len(proof)} lower components in {time.perf_counter()-t:.3f}s")
        print("  free:",{j:tuple(map(str,p)) for j,p in X.items() if j not in a})


if __name__=="__main__":
    main()
