"""Independently challenge the exact bounds and outcome semantics."""

import copy
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
import json
from random import Random
import sys
import unittest

from anytime import Bracket, load_ref, pack, replay, run_hard
from check import classic
from generate import check_lower, hard_fixture, propose_draft, repair
from upper import verify_upper
from verify_lower import ProofRejected, verify_log


def dec(q):
    q=Q(q)
    return D(q.numerator)/D(q.denominator)


def hard_oracle(X):
    """Independent 90-digit closed evaluation of the nested hard fixture."""
    with localcontext() as ctx:
        ctx.prec=90
        for j in "BD":
            x,y=X[j]
            # Both free labels are strictly inside the fixed anchor hull.
            assert 0<y<7 and 0<x-y/7<8

        def length(a,b):
            x,y=(dec(u-v) for u,v in zip(X[a],X[b]))
            return (x*x+y*y).sqrt()

        t=8+D(50).sqrt()
        ln2=D(2).ln()
        def block(*terms):
            return t*sum((m*(v*ln2/t).exp() for m,v in terms),D(0)).ln()/ln2

        inner=block((1,2*length("A","B")+length("B","D")),
                    (2,3*length("B","E")))
        return (block((2,inner+3*length("C","D")),(3,2*inner+2*length("D","F")))
                +length("A","D")+2*length("B","C")+2*length("B","F"))


class AnytimeChecks(unittest.TestCase):
    def test_baseline_against_prior_verifier_and_ledger_monotonicity(self):
        n,a,X=hard_fixture(REF)
        q=propose_draft(REF,n,X)
        cert,_=repair(REF,n,a,q)
        n,a,out,trail=run_hard(REF)
        self.assertEqual(trail[0][1],check_lower(REF,n,a,cert))
        self.assertEqual(trail[0][2],verify_upper(n,a,X,36))
        for one,two in zip(trail,trail[1:]):
            self.assertLessEqual(one[1],two[1])
            self.assertGreaterEqual(one[2],two[2])
        self.assertGreater(trail[0][2]-trail[0][1],Q(1,10))
        self.assertGreater(out.gap(),0)
        self.assertLess(out.gap(),Q(1,10**11))
        with localcontext() as ctx:
            ctx.prec=90
            self.assertLess(dec(out.lo),hard_oracle(out.candidate))
            self.assertLessEqual(hard_oracle(out.candidate),dec(out.hi))

    def test_tolerance_is_not_attainment_and_exhaustion_is_valid(self):
        _,_,x,t=run_hard(REF,stage_budget=1,tol=Q(1,100))
        self.assertEqual(len(t),1)
        self.assertEqual(x.status(Q(1,100)),"budget_exhausted_unresolved")
        _,_,y,t=run_hard(REF,stage_budget=6,tol=Q(1,10000))
        self.assertEqual(len(t),2)
        self.assertEqual(y.status(Q(1,10000)),"tolerance_met_not_attainment")
        self.assertGreater(y.gap(),0)

    def test_packet_roundtrip_and_negative_controls(self):
        n,a,b,_=run_hard(REF)
        p=json.loads(json.dumps(pack(n,a,b)))
        exact=replay(REF,p)
        self.assertEqual((b.lo,b.hi),(exact.lo,exact.hi))
        anchor=copy.deepcopy(p)
        anchor["placement"]["A"][0]=[1,2]
        with self.assertRaisesRegex(ValueError,"anchor moved"):
            replay(REF,anchor)
        mixture=copy.deepcopy(p)
        mixture["lower"][0][0]=[-1,1]
        with self.assertRaisesRegex(ProofRejected,"mixture weights"):
            replay(REF,mixture)
        a_bad=copy.deepcopy(p)
        a_bad["lower"][0][1][1]["lower"][0]=[100,1]
        with self.assertRaisesRegex(ProofRejected,"log"):
            replay(REF,a_bad)
        one=copy.deepcopy(p)
        one["lower"]=one["lower"][:1]
        one["lower"][0][0]=[1,1]
        with self.assertRaisesRegex(ProofRejected,"unbalanced"):
            replay(REF,one)

    def test_two_deliberately_different_outcomes(self):
        l,u,n,a,X,p=classic(REF,False)
        b=Bracket()
        b.send_lower(n,a,p)
        b.send_upper(n,a,X,44)
        self.assertEqual((b.lo,b.hi),(22,22))
        self.assertEqual(b.status(Q(0)),"attained")
        l,u,n,a,X,p=classic(REF,True)
        b=Bracket()
        b.send_lower(n,a,p)
        b.send_upper(n,a,X,44)
        self.assertEqual(b.lo,16)
        self.assertGreater(b.hi,16)
        self.assertEqual(b.status(Q(1,10**8)),"tolerance_met_not_attainment")
        with self.assertRaisesRegex(ValueError,"distinct"):
            b.send_upper(n,a,a|{"B":a["C"]},44)
        # Rejected upper evidence must leave the accepted bracket alone.
        self.assertEqual((b.lo,b.hi),(l,u))

    def test_independent_integer_power_comparison_for_verify_log(self):
        rng=Random(9598116)
        accept=reject=0
        for _ in range(96):
            a=Q(rng.randrange(10,100),rng.randrange(1,11))
            b=Q(rng.randrange(0,40),rng.randrange(1,10))
            s,t=b.numerator,b.denominator
            valid=pow(a.numerator,t)>=pow(a.denominator,t)*(1<<s)
            if valid:
                self.assertEqual(verify_log(a,b),b)
                accept+=1
            else:
                with self.assertRaises(ProofRejected):
                    verify_log(a,b)
                reject+=1
        self.assertGreater(accept,20)
        self.assertGreater(reject,20)


def main():
    global REF
    if len(sys.argv)<2:
        raise SystemExit("usage: verify_experiment.py PATH_TO_PINNED_98_CHECKER [-v]")
    REF=load_ref(sys.argv.pop(1))
    unittest.main()


if __name__=="__main__":
    main()
