#!/usr/bin/env python3
"""Independent exact codeword and projection-rank oracle; no tensor contraction."""
import itertools
import math
import re
import sys
from collections import Counter

DIRECT_LIMIT = 100_000
TRANSFER_LIMIT = 250_000
STATE_LIMIT = 20_000

def histogram(words, n):
    counts = Counter(sum(x != 0 for x in word) for word in set(words))
    return tuple(counts[i] for i in range(n + 1))

def message_image(rows, q):
    n = len(rows[0])
    for coefficients in itertools.product(range(q), repeat=len(rows)):
        yield tuple(sum(c * row[i] for c, row in zip(coefficients, rows)) % q for i in range(n))

def hamming_rows():
    rows = []
    for position in (3, 5, 6, 7):
        row = [int(i == position) for i in range(1, 8)]
        for p in (1, 2, 4):
            row[p - 1] = int(bool(position & p))
        rows.append(row)
    return rows

def reed_muller_rows(degree):
    variables = [tuple((i >> b) & 1 for b in range(4)) for i in range(16)]
    return [[math.prod(point[j] for j in v) for point in variables]
            for r in range(degree + 1) for v in itertools.combinations(range(4), r)]

def ternary_rows(blocks):
    rows = []
    for b in range(blocks):
        for base in ((1, 0, 1, 1), (0, 1, 1, 2)):
            row = [0] * (4 * blocks)
            row[4*b:4*b+4] = base
            rows.append(row)
    return rows

def use_vector(basis, vector, q):
    """Add an independent canonical echelon vector, or return False."""
    v = list(vector)
    for i, p in sorted(basis.items()):
        if v[i]:
            a = v[i]
            v = [(x-a*y) % q for x, y in zip(v, p)]
    for i, a in enumerate(v):
        if a:
            inv = pow(a, -1, q)
            basis[i] = [(x*inv) % q for x in v]
            return True
    return False

def shortened_public_code():
    # The published parent polynomials in descending exponents, expressed
    # here as degree/coefficient mappings. Enumerate all parent messages
    # directly by cyclic convolution and retain words with coordinate 30 = 0.
    # This never uses the Rust shortening elimination or trellis basis.
    poly = (
        {9:2,8:2,5:2,2:2,1:1,0:1},
        {9:2,8:1,6:1,5:2,4:2,3:2,2:1,1:2,0:1},
        {7:2,6:1,5:1,4:1,3:2,2:2,1:1,0:1},
    )
    words = set()
    basis = {}
    for message in itertools.product(range(3), repeat=10):
        last = sum(c * message[(9-j) % 10] for j,c in poly[2].items()) % 3
        if last:
            continue
        word = tuple(sum(c * message[(i-j) % 10] for j,c in p.items()) % 3
                     for b,p in enumerate(poly) for i in range(9 if b==2 else 10))
        if word not in words:
            words.add(word)
            if len(basis) < 9:
                use_vector(basis, word, 3)
    assert len(words) == 3**9 and len(basis) == 9
    return list(basis.values()), histogram(words, 29)

def make_cases():
    hamming = hamming_rows()
    simplex = [[int(bool(i & p)) for i in range(1,8)] for p in (1,2,4)]
    # Independently impose the binary Hamming parity checks on all 2^7 words.
    hamming_words = [w for w in itertools.product(range(2),repeat=7)
                     if all(sum(w[i-1] for i in range(1,8) if i&p)%2 == 0 for p in (1,2,4))]
    hamming_hist = histogram(hamming_words,7)
    extended_hist = histogram((w+(sum(w)%2,) for w in hamming_words),8)
    grassl_rows, grassl_hist = shortened_public_code()
    specs = {
        "zero": (2,4,0,[[0]*4],None,None),
        "free_ternary_symbol": (3,1,1,[[1]],(1,2),None),
        "redundant_repetition": (3,4,1,[[1]*4,[2]*4,[0]*4],None,None),
        "binary_hamming": (2,7,4,hamming,hamming_hist,None),
        "binary_simplex": (2,7,3,simplex,None,None),
        "extended_hamming": (2,8,4,[r+[sum(r)%2] for r in hamming],extended_hist,None),
        "reed_muller_first": (2,16,5,reed_muller_rows(1),None,None),
        "reed_muller_second": (2,16,11,reed_muller_rows(2),None,None),
        "ternary_hamming": (3,4,2,ternary_rows(1),None,None),
        "ternary_blocks_3": (3,12,6,ternary_rows(3),None,[4*i+j for j in range(4) for i in range(3)]),
        "shortened_quasi_cyclic": (3,29,9,grassl_rows,grassl_hist,[10*b+i for i in range(10) for b in range(3) if 10*b+i<29]),
        "ternary_blocks_25": (3,100,50,ternary_rows(25),
                              tuple(math.comb(25,i//3)*8**(i//3) if i%3==0 and i//3<=25 else 0 for i in range(101)),
                              [4*i+j for j in range(4) for i in range(25)]),
    }
    cases = {}
    for name,(q,n,k,rows,h,alternate) in specs.items():
        if h is None:
            h=histogram(message_image(rows,q),n)
        assert len(h)==n+1 and h[0]==1 and sum(h)==q**k
        orders={"natural":list(range(n))}
        if alternate is not None:
            orders["interleaved"]=alternate
        cases[name]=(q,n,k,rows,h,orders)
    return cases

def macwilliams(weights,q):
    """Homogeneous MacWilliams transform evaluated by integer binomials."""
    n=len(weights)-1
    total=sum(weights)
    result=[]
    for w in range(n+1):
        a=0
        for i,count in enumerate(weights):
            if count:
                a+=count*sum((-1)**j*math.comb(i,j)*math.comb(n-i,w-j)*(q-1)**(w-j)
                             for j in range(max(0,w-(n-i)),min(i,w)+1))
        value,remainder=divmod(a,total)
        assert remainder==0 and value>=0
        result.append(value)
    return tuple(result)

def duality(cases):
    pairs=(("binary_hamming","binary_simplex"),
           ("extended_hamming","extended_hamming"),
           ("reed_muller_first","reed_muller_second"),
           ("ternary_hamming","ternary_hamming"))
    for left,right in pairs:
        q,n,k,a,weights,_=cases[left]
        q2,n2,k2,b,dual,_=cases[right]
        assert q==q2 and n==n2 and k+k2==n
        assert all(sum(x*y for x,y in zip(r,s))%q==0 for r in a for s in b)
        assert macwilliams(weights,q)==dual and macwilliams(dual,q)==weights
    h=cases["shortened_quasi_cyclic"][4]
    assert all(v==0 for v in h[1:13]) and h[13]==266
    assert cases["extended_hamming"][4] == (1,0,0,0,14,0,0,0,1)
    assert cases["ternary_hamming"][4] == (1,0,0,8,0)

def independent_profile(rows,q,order):
    """Projected ranks by incremental column elimination, not span reduction."""
    def prefix(labels):
        basis={}
        result=[0]
        for j in labels:
            use_vector(basis, [r[j] for r in rows], q)
            result.append(len(basis))
        return result
    a=prefix(order)
    b=prefix(reversed(order))[::-1]
    k=a[-1]
    assert k==b[0]
    states=tuple(q**(x+y-k) for x,y in zip(a,b))
    transitions=tuple(q**(a[i+1]+b[i]-k) for i in range(len(order)))
    return k,states,transitions

def integers(text):
    return tuple(map(int,text.split(",")))

def check(path):
    cases=make_cases()
    duality(cases)
    expected_profiles={}
    for name,(q,n,k,rows,weights,orders) in cases.items():
        for label,order in orders.items():
            dim,states,edges=independent_profile(rows,q,order)
            assert dim==k and states[0]==states[-1]==1
            expected_profiles[name,label]=(q,n,k,tuple(order),states,edges)

    profiles,histograms,skips,failures,pathwork,transferwork={},{},{},{},{},{}
    with open(path,encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip() or line.startswith("#"):
                continue
            kind,trial,name,label,*data=line.strip().split("\t")
            trial=int(trial)
            assert trial>=1 and name in cases
            key=(trial,name,label)
            if kind=="profile":
                assert key not in profiles
                q,n,k=map(int,data[:3])
                order,states,edges=map(integers,data[3:6])
                assert len(data)==7 and int(data[6])>=0
                profiles[key]=(q,n,k,order,states,edges)
                assert profiles[key]==expected_profiles[name,label]
            elif kind=="hist":
                route,values,elapsed=data
                assert int(elapsed)>=0 and (*key,route) not in histograms
                histograms[(*key,route)]=integers(values)
                assert histograms[(*key,route)]==cases[name][4]
            elif kind=="skip":
                route,reason,limit=data
                assert (*key,route) not in skips
                skips[(*key,route)]=(reason,int(limit))
            elif kind=="failure":
                route,error=data
                assert (*key,route) not in failures
                failures[(*key,route)]=error
            elif kind=="pathwork":
                assert len(data)==3 and key not in pathwork
                build,products,peak=map(int,data)
                assert build>=0 and products>=0 and peak>=1
                pathwork[key]=(products,peak)
            elif kind=="transferwork":
                route,*stats=data
                assert len(stats)==8 and (*key,route) not in transferwork
                terms,products,work,bytes_,peak,setup,arithmetic_work,arithmetic_bytes=map(int,stats)
                assert all(x>=0 for x in (terms,products,work,bytes_,peak,setup,arithmetic_work,arithmetic_bytes))
                transferwork[(*key,route)]=(terms,products,work,bytes_,peak,arithmetic_work,arithmetic_bytes)
            else:
                raise ValueError(f"unknown record {line!r}")

    trials={key[0] for key in profiles}
    assert trials==set(range(1,max(trials)+1)) and trials
    wanted_profiles={(t,*key) for t in trials for key in expected_profiles}
    assert set(profiles)==wanted_profiles
    wanted_hist,wanted_skip,wanted_failure,wanted_path,wanted_transfer=set(),set(),set(),set(),set()
    stable={}
    for t in trials:
        for name,(q,n,k,rows,weights,orders) in cases.items():
            direct=(t,name,"base","direct")
            if q**len(rows)>DIRECT_LIMIT:
                wanted_skip.add(direct)
                assert skips[direct]==("message_limit",DIRECT_LIMIT)
            else:
                wanted_hist.add(direct)
            for label in orders:
                key=(t,name,label)
                *_,states,edges=profiles[key]
                if max(states)>STATE_LIMIT:
                    f=(*key,"trellis")
                    wanted_failure.add(f)
                    observed = re.fullmatch(r"StateLimit \{ boundary: (\d+), required: CodePrimePower \{ prime: (\d+), exponent: (\d+) \}, limit: (\d+) \}",failures[f])
                    assert observed
                    boundary,prime,exponent,limit=map(int,observed.groups())
                    assert prime==q
                    assert boundary==next(i for i,s in enumerate(states) if s>STATE_LIMIT)
                    assert prime**exponent==states[boundary] and limit==STATE_LIMIT
                    continue
                wanted_hist.add((*key,"path"))
                wanted_path.add(key)
                terms=sum(e*(i+1) for i,e in enumerate(edges))
                dimensions=[state*(i+1) for i,state in enumerate(states)]
                products,peak=pathwork[key]
                assert products<=terms and peak==max(dimensions)
                assert stable.setdefault((name,label,"path"),pathwork[key])==pathwork[key]
                if terms>TRANSFER_LIMIT:
                    f=(*key,"transfer")
                    wanted_skip.add(f)
                    assert skips[f]==("term_limit",terms)
                    continue
                route="wide" if max(weights)>2**63-1 else "signed"
                if route=="wide":
                    f=(*key,"signed")
                    wanted_failure.add(f)
                    assert "ArithmeticOverflow" in failures[f]
                f=(*key,route)
                wanted_hist.add(f)
                wanted_transfer.add(f)
                emitted,joined,work,bytes_,peak,arithmetic_work,arithmetic_bytes=transferwork[f]
                assert emitted==terms and joined<=products
                if route=="wide":
                    assert arithmetic_work>0 and arithmetic_bytes>0
                else:
                    assert arithmetic_work==arithmetic_bytes==0
                assert peak==max(a*b for a,b in zip(dimensions,dimensions[1:]))
                assert stable.setdefault((name,label,route),transferwork[f])==transferwork[f]
    assert set(histograms)==wanted_hist and set(skips)==wanted_skip
    assert set(failures)==wanted_failure and set(pathwork)==wanted_path
    assert set(transferwork)==wanted_transfer
    for name,(q,n,k,_,weights,orders) in cases.items():
        distance=next((i for i in range(1,n+1) if weights[i]),None)
        print(f"{name}: q={q}, [{n},{k},{distance}], {sum(weights)} words, max coefficient {max(weights)}")
    print(f"Verified {len(profiles)} exact trellis profiles, {len(histograms)} complete histograms, "
          f"{len(skips)} explicit skips and {len(failures)} checked failures; four MacWilliams dual pairs.")

if __name__=="__main__":
    if len(sys.argv)!=2:
        sys.exit("usage: code_weight_enumerator_oracle.py PATH_TO_EXAMPLE_TSV")
    check(sys.argv[1])

