"""Bounded anytime certificates for pinned #98/#116 research fixtures."""

from dataclasses import dataclass
from fractions import Fraction as Q
import argparse
import json
import sys
import time

from check import fmt_out, load_ref, save_packet
from generate import hard_fixture, propose_draft, repair
from search import refine
from upper import hull, euclidean_upper, log2_bounds, verify_upper
import verify_lower as verifier


@dataclass(frozen=True)
class Stage:
    newton: int
    policy_bits: int
    angle_bits: int
    log_bits: int
    upper_bits: int


STAGES=(
    Stage(0,15,16,8,36),  # published #116 packet for the baseline
    Stage(0,23,24,24,48), # isolate precision alone at same point
    Stage(1,23,24,24,48), # conditional stationarity refinement
    Stage(4,33,34,32,56),
    Stage(7,40,41,40,60),
    Stage(10,48,48,44,64),
)


class Refined:
    """Adapter for the #116 proposal/forest code, not replayed for checking."""

    def __init__(self,ref,log_bits):
        self.ref,self.log_bits=ref,log_bits
        self.cache={}

    def __getattr__(self,key):
        return getattr(self.ref,key)

    def rounded_log_below(self,arg,denominator=None):
        # The analytic verifier independently compares 2**lower to arg.
        if arg not in self.cache:
            lo,hi=log2_bounds(arg,self.log_bits)
            self.cache[arg]=lo if lo==hi else max(Q(0),lo-Q(1,1<<self.log_bits))
        return self.cache[arg]

    @staticmethod
    def exact_force(nodes,proof):
        f,r,_=verifier.component(nodes,proof)
        return f,r


def p_dot(f,X):
    return sum((a*x+b*y for j,(a,b) in f.items() for x,y in (X[j],)),Q(0))


def loose_breakdown(nodes,X,draft,lo,upper,precision=56):
    """Report directed local-slack intervals plus exact signed repair effect."""
    f,reach,nodes_with_arc=verifier.component(nodes,draft)
    stage_work=p_dot(f,X)
    arc_lo=arc_hi=ln_lo=ln_hi=Q(0)
    for i,c,g in nodes_with_arc:
        n=nodes[i]
        h=hull([X[j] for j in n.support])
        sides=[euclidean_upper(p,q,precision) for p,q in zip(h,h[1:]+h[:1])]
        d_hi=sum(sides,Q(0))/2
        d_lo=max(Q(0),d_hi-Q(len(sides),1<<(precision+1)))
        if n.kind=="diag":
            aa,bb=log2_bounds(n.d,precision)
        else:
            aa=bb=Q(0)
            for x,(_,m) in zip(draft[i].q,n.edges):
                if x:
                    l,u=log2_bounds(m/x,precision)
                    aa+=x*l; bb+=x*u
        c_lo=max(Q(0),reach[i]*aa-c)
        c_hi=reach[i]*bb-c
        ln_lo+=c_lo*d_lo
        ln_hi+=c_hi*d_hi
        arc_lo+=c*max(Q(0),d_lo-p_dot(g,X))
        arc_hi+=c*(d_hi-p_dot(g,X))
    # "Residual" includes any Gibbs loss and the rounding gap in the upper
    # value. At a posed feasible point both terms are nonnegative.
    rest_lo=max(Q(0),upper-stage_work-ln_hi-arc_hi)
    rest_hi=upper-stage_work-ln_lo-arc_lo
    return {"log":(ln_lo,ln_hi),"arc":(arc_lo,arc_hi),
            "repair":(stage_work-lo,)*2,"policy_and_upper":(rest_lo,rest_hi)}


@dataclass
class Bracket:
    lo: Q|None=None
    hi: Q|None=None
    proof: tuple|None=None
    candidate: dict|None=None
    upper_bits: int|None=None

    def send_lower(self,nodes,a,proof):
        v=verifier.lower(nodes,a,proof)
        if self.hi is not None and v>self.hi:
            raise RuntimeError("verified mathematical inconsistency")
        if self.lo is None or v>self.lo:
            self.lo,self.proof=v,proof
        return v

    def send_upper(self,nodes,a,X,bits):
        v=verify_upper(nodes,a,X,bits)
        if self.lo is not None and v<self.lo:
            raise RuntimeError("verified mathematical inconsistency")
        if self.hi is None or v<self.hi:
            self.hi,self.candidate,self.upper_bits=v,dict(X),bits
        return v

    def gap(self):
        return None if self.lo is None or self.hi is None else self.hi-self.lo

    def status(self,tol):
        gap=self.gap()
        if gap==0:
            return "attained"
        if gap is not None and gap<=tol:
            return "tolerance_met_not_attainment"
        return "budget_exhausted_unresolved"


def run_hard(ref,stage_budget=6,tol=Q(1,1<<34)):
    if not 1<=stage_budget<=len(STAGES) or not Q(0)<=tol<=1:
        raise ValueError("outside stage/tolerance budget")
    n,a,initial=hard_fixture(ref)
    out=Bracket()
    trail=[]
    for i,s in enumerate(STAGES[:stage_budget]):
        X=refine(n,a,initial,s.newton) if s.newton else initial
        stage=[]
        this_hi=None
        # These proposals are independent; declining one cannot weaken an
        # existing endpoint or prevent trying the other.
        try:
            this_hi=out.send_upper(n,a,X,s.upper_bits)
        except (ValueError,ArithmeticError) as e:
            stage.append(("upper",str(e)))
        breakdown=None
        mass=None
        try:
            helper=ref if i==0 else Refined(ref,s.log_bits)
            draft=propose_draft(helper,n,X,None,s.policy_bits,s.angle_bits,256)
            p,mass=repair(helper,n,a,draft)
            this_lo=out.send_lower(n,a,p)
        except (ValueError,ArithmeticError) as e:
            stage.append(("lower",str(e)))
        else:
            if this_hi is not None:
                try:
                    breakdown=loose_breakdown(n,X,draft,this_lo,this_hi)
                except (ValueError,ArithmeticError) as e:
                    stage.append(("diagnostic",str(e)))
        trail.append((i,out.lo,out.hi,mass,breakdown,stage))
        if out.status(tol)!="budget_exhausted_unresolved":
            break
    return n,a,out,trail


def load_packet(ref,data):
    if data["format"]!="adelica-anchored-anytime-experiment-v1":
        raise ValueError("unrecognized research packet")
    n=tuple(ref.Node(x["kind"],tuple(x["support"]),tuple(map(tuple,x["edges"])),x["d"])
            for x in data["nodes"])
    a={j: tuple(Q(*u) for u in xy) for j,xy in data["anchors"].items()}
    X={j: tuple(Q(*u) for u in xy) for j,xy in data["placement"].items()}
    proof=tuple((Q(*w),tuple(ref.Local(tuple(Q(*x) for x in cs["q"]),
                                  tuple(Q(*x) for x in cs["lower"]),
                                  tuple(tuple(Q(*x) for x in u) for u in cs["ends"]),
                                  tuple(map(tuple,cs["labels"]))) for cs in group))
                for w,group in data["lower"])
    return n,a,X,proof,data["upper_bits"]


def replay(ref,data):
    n,a,X,proof,bits=load_packet(ref,data)
    result=Bracket()
    result.send_lower(n,a,proof)
    result.send_upper(n,a,X,bits)
    return result


def pack(n,a,b):
    if b.gap() is None:
        raise ValueError("incomplete packet cannot be exported as a bracket")
    return save_packet(n,a,b.candidate,b.proof)|{
        "format":"adelica-anchored-anytime-experiment-v1","upper_bits":b.upper_bits}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",required=True)
    parser.add_argument("--stages",type=int,default=6)
    parser.add_argument("--tol",type=Q,default=Q(1,1<<34))
    parser.add_argument("--json",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    ref=load_ref(args.reference)
    if args.replay:
        out=replay(ref,json.load(sys.stdin))
        print(fmt_out(out.lo,False),fmt_out(out.hi,True),out.status(args.tol))
        return
    start=time.perf_counter()
    n,a,out,trail=run_hard(ref,args.stages,args.tol)
    packet=pack(n,a,out)
    if args.json:
        json.dump(packet,sys.stdout)
        return
    for i,lo,hi,mass,detail,rejected in trail:
        print(i,fmt_out(lo,False),fmt_out(hi,True),"gap",f"{float(hi-lo):.6g}",
              "repair_mass",None if mass is None else f"{float(mass):.4g}")
        if detail is not None:
            print("  slack", {k:tuple(f"{float(x):.6g}" for x in v) for k,v in detail.items()})
        if rejected:
            print("  rejected",rejected)
    q=replay(ref,json.loads(json.dumps(packet)))
    if (q.lo,q.hi)!=(out.lo,out.hi):
        raise RuntimeError("packet drift")
    print(out.status(args.tol),f"{time.perf_counter()-start:.3f}s")


if __name__=="__main__":
    main()
