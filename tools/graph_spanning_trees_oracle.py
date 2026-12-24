#!/usr/bin/env python3
"""Independent graph, Bareiss determinant, tree enumeration and Smith oracle."""
import itertools
import math
import sys

PRIMES = (
    18446744073709551557, 18446744073709551533, 18446744073709551521,
    18446744073709551437, 18446744073709551427, 18446744073709551359,
)
SMALL_FIELDS=(2,3,5,7)
SMITH_ORDER=7
WIDE_ORDER=24

def grid(w,h,root):
    edges=[]
    for y,x in itertools.product(range(h),range(w)):
        u=y*w+x
        if x+1<w: edges.append((u,u+1,1))
        if y+1<h: edges.append((u,u+w,1))
    return w*h,root,edges

def complete(n):
    return n,0,[(a,b,1) for a,b in itertools.combinations(range(n),2)]

def cases():
    path=[(i,i+1,1) for i in range(5)]
    return {
        "path6":(6,0,path),
        "cycle6":(6,0,path+[(0,5,1)]),
        "weighted_triangle":(3,0,[(0,1,2),(0,2,3),(1,2,5)]),
        "complete8":complete(8),
        "bipartite3x4":(7,0,[(u,v,1) for u,v in itertools.product(range(3),range(3,7))]),
        "two_triangles":(6,0,[(a,b,1) for vertices in ((0,1,2),(3,4,5)) for a,b in itertools.combinations(vertices,2)]),
        "isolated_vertex":(4,0,[(0,1,1),(0,2,1),(1,2,1)]),
        "grid3x4_corner":grid(3,4,0),
        "grid3x4_center":grid(3,4,4),
        "grid5x5":grid(5,5,12),
        "grid6x6":grid(6,6,14),
        "grid8x8":grid(8,8,27),
        "grid10x10":grid(10,10,44),
        "complete16":complete(16),
    }

def minor(n,root,edges):
    # Independently build the complete weighted Laplacian, then delete a row
    # and column rather than directly filling the reduced sparse offsets.
    a=[[0]*n for _ in range(n)]
    for i,j,w in edges:
        assert 0<=i<j<n and w>0
        a[i][i]+=w
        a[j][j]+=w
        a[i][j]-=w
        a[j][i]-=w
    return [[v for j,v in enumerate(row) if j!=root] for i,row in enumerate(a) if i!=root]

def bareiss(matrix):
    a=[row[:] for row in matrix]
    n=len(a)
    if n==0: return 1
    sign=1
    previous=1
    for k in range(n-1):
        pivot_row=next((i for i in range(k,n) if a[i][k]),None)
        if pivot_row is None: return 0
        if pivot_row!=k:
            a[k],a[pivot_row]=a[pivot_row],a[k]
            sign=-sign
        pivot=a[k][k]
        for i in range(k+1,n):
            for j in range(k+1,n):
                quotient,remainder=divmod(a[i][j]*pivot-a[i][k]*a[k][j],previous)
                assert remainder==0
                a[i][j]=quotient
            a[i][k]=0
        previous=pivot
    return sign*a[-1][-1]

def component_count(n,edges):
    parent=list(range(n))
    def find(i):
        while parent[i]!=i: i=parent[i]
        return i
    for a,b,_ in edges:
        parent[find(a)]=find(b)
    return len({find(i) for i in range(n)})

def tree_sum(n,edges):
    # For n-1 edges, connectivity is equivalent to being a spanning tree.
    # A weighted tree contributes the product of its edge multiplicities.
    return sum(math.prod(w for _,_,w in choice)
               for choice in itertools.combinations(edges,n-1)
               if component_count(n,choice)==1)

def rank_mod(matrix,p):
    a=[[x%p for x in row] for row in matrix]
    r=0
    for j in range(len(a[0])):
        pivot=next((i for i in range(r,len(a)) if a[i][j]),None)
        if pivot is None: continue
        a[r],a[pivot]=a[pivot],a[r]
        inv=pow(a[r][j],-1,p)
        for i in range(r+1,len(a)):
            if a[i][j]:
                factor=a[i][j]*inv%p
                for c in range(j,len(a[i])):
                    a[i][c]=(a[i][c]-factor*a[r][c])%p
        r+=1
        if r==len(a): break
    return r

def smith_factors(matrix):
    """GCDs of all minors, independent of any Smith reduction/tape."""
    n=len(matrix)
    factors=[]
    previous=1
    for k in range(1,n+1):
        divisor=0
        subsets=list(itertools.combinations(range(n),k))
        for rows,cols in itertools.product(subsets,repeat=2):
            sub=[[matrix[i][j] for j in cols] for i in rows]
            divisor=math.gcd(divisor,bareiss(sub))
            if divisor==1: break
        if divisor==0: break
        value,remainder=divmod(divisor,previous)
        assert remainder==0 and value>0
        factors.append(value)
        previous=divisor
    assert all(b%a==0 for a,b in zip(factors,factors[1:]))
    return tuple(factors)

def enough_primes(bound):
    prefix=[]
    product=1
    for p in PRIMES:
        if product>2*bound: break
        prefix.append(p)
        product*=p
    assert product>2*bound
    return tuple(prefix),product

def expected():
    # Pairwise coprimality is sufficient for the independent CRT threshold
    # check. The Rust execution validates every modulus as a prime field.
    assert all(math.gcd(a,b)==1 for a,b in itertools.combinations(PRIMES,2))
    answer={}
    subsets_checked=0
    for name,(n,root,edges) in cases().items():
        matrix=minor(n,root,edges)
        det=bareiss(matrix)
        assert det>=0
        components=component_count(n,edges)
        rank=n-components
        assert (det!=0)==(components==1)
        if math.comb(len(edges),n-1)<=50_000:
            assert tree_sum(n,edges)==det
            subsets_checked+=math.comb(len(edges),n-1)
        # Standard closed form controls independent of Bareiss.
        if name=="path6": assert det==1
        if name=="cycle6": assert det==6
        if name=="weighted_triangle": assert det==31
        if name.startswith("complete"): assert det==n**(n-2)
        if name=="bipartite3x4": assert det==3**3*4**2
        degree=math.prod(matrix[i][i] for i in range(n-1))
        generic=math.prod(sum(map(abs,row)) for row in matrix)
        assert det<=degree<=generic
        ranks={p:rank_mod(matrix,p) for p in SMALL_FIELDS}
        assert all(r<=rank for r in ranks.values())
        factors=smith_factors(matrix) if n-1<=SMITH_ORDER else None
        if factors is not None:
            assert len(factors)==rank
            if rank==n-1: assert math.prod(factors)==det
            assert all(sum(d%p!=0 for d in factors)==ranks[p] for p in SMALL_FIELDS)
        sparse=tuple((i*(n-1)+j,v) for i,row in enumerate(matrix) for j,v in enumerate(row) if v)
        answer[name]=(n,root,edges,det,rank,generic,degree,ranks,factors,sparse)
    assert answer["grid3x4_corner"][3]==answer["grid3x4_center"][3]
    assert answer["grid3x4_corner"][6]>answer["grid3x4_center"][6]
    assert answer["cycle6"][7][2]<answer["cycle6"][4]
    assert answer["cycle6"][7][3]<answer["cycle6"][4]
    assert answer["grid10x10"][3]>2**127
    return answer,subsets_checked

def tuples(s):
    return tuple(tuple(map(int,item.split(":"))) for item in s.split(",") if item)

def check(path):
    ref,subsets_checked=expected()
    graphs,counts,residues,ranks,smith,wide,skips,replays,insufficient={},{},{},{},{},{},{},{},{}
    with open(path,encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip() or line.startswith("#"): continue
            kind,trial,name,*data=line.strip().split("\t")
            trial=int(trial)
            assert trial>=1 and name in ref
            key=(trial,name)
            if kind=="graph":
                assert key not in graphs and len(data)==4
                n,root=map(int,data[:2])
                edges,entries=map(tuples,data[2:])
                actual=ref[name]
                assert (n,root)==actual[:2]
                assert sorted(edges)==sorted(actual[2])
                assert entries==actual[-1]
                graphs[key]=(n,root)
            elif kind=="count":
                route,*values=data
                assert len(values)==7 and (key,route) not in counts
                bound,mod,value,number,work,bytes_,elapsed=map(int,values)
                assert work>=0 and bytes_>=0 and elapsed>=0
                counts[key,route]=(bound,mod,value,number,work,bytes_)
            elif kind=="residue":
                route,p,r=data
                p,r=int(p),int(r)
                assert (key,route,p) not in residues
                residues[key,route,p]=r
            elif kind=="rank":
                p,r,det=map(int,data)
                assert (key,p) not in ranks
                ranks[key,p]=(r,det)
            elif kind=="smith":
                r,factors,ops,us,replay_us=data
                assert key not in smith
                assert int(us)>=0 and int(replay_us)>=0
                smith[key]=(int(r),tuple(map(int,factors.split(","))) if factors else (),int(ops))
            elif kind=="wide":
                value,r,ops,us,replay_us=map(int,data)
                assert key not in wide and us>=0 and replay_us>=0
                wide[key]=(value,r,ops)
            elif kind=="skip":
                route,why,cap=data
                assert (key,route) not in skips
                skips[key,route]=(why,int(cap))
            elif kind=="replay":
                work,bytes_,us=map(int,data)
                assert key not in replays and min(work,bytes_,us)>=0
                replays[key]=(work,bytes_)
            elif kind=="insufficient":
                assert key not in insufficient
                insufficient[key]=tuple(map(int,data))
            else: raise ValueError(f"unknown line: {line!r}")
    trials={key[0] for key in graphs}
    assert trials==set(range(1,max(trials)+1)) and trials
    wanted_graphs={(t,n) for t in trials for n in ref}
    assert set(graphs)==wanted_graphs==set(replays)
    wc,wr,w_rank,w_smith,w_wide,w_skip,w_insufficient=set(),set(),set(),set(),set(),set(),set()
    stable={}
    for key in wanted_graphs:
        t,name=key
        n,root,edges,det,rank,generic,degree,expected_ranks,factors,sparse=ref[name]
        for route,bound in (("generic",generic),("degree",degree),("laplacian",degree)):
            rc=(key,route);wc.add(rc)
            prefix,modulus=enough_primes(bound)
            observed=counts[rc]
            assert observed[:4]==(bound,modulus,det,len(prefix)), (key,route,observed)
            assert stable.setdefault((name,route),observed)==observed
            for p in prefix:
                r=(key,route,p);wr.add(r)
                assert residues[r]==det%p
        prefix,modulus=enough_primes(degree)
        if prefix:
            w_insufficient.add(key)
            assert insufficient[key]==(modulus//prefix[-1],degree)
            assert insufficient[key][0]<=2*degree
        assert stable.setdefault((name,"replay"),replays[key])==replays[key]
        for p in SMALL_FIELDS:
            r=key,p;w_rank.add(r)
            assert ranks[r]==(expected_ranks[p],det%p)
        if factors is not None:
            w_smith.add(key)
            assert smith[key][:2]==(rank,factors) and smith[key][2]>=0
            assert stable.setdefault((name,"smith"),smith[key])==smith[key]
        else:
            sk=(key,"smith");w_skip.add(sk)
            assert skips[sk]==("order_limit",SMITH_ORDER)
        if n-1<=WIDE_ORDER:
            w_wide.add(key)
            assert wide[key][:2]==(det,rank) and wide[key][2]>=0
            assert stable.setdefault((name,"wide"),wide[key])==wide[key]
        else:
            sk=(key,"wide");w_skip.add(sk)
            assert skips[sk]==("order_limit",WIDE_ORDER)
    assert set(counts)==wc and set(residues)==wr and set(ranks)==w_rank
    assert set(smith)==w_smith and set(wide)==w_wide
    assert set(skips)==w_skip and set(insufficient)==w_insufficient
    for name,(_,_,_,det,rank,generic,degree,_,_,_) in ref.items():
        g,_=enough_primes(generic); d,_=enough_primes(degree)
        print(f"{name}: {det} trees, rational rank {rank}, prime passes {len(g)} -> {len(d)}")
    print(f"Verified {len(graphs)} graph cofactors, {len(counts)} exact reconstructions, "
          f"{len(residues)} congruences, {len(ranks)} prime ranks, {len(smith)} Smith tables, "
          f"{len(wide)} rational replay outcomes, {len(insufficient)} insufficient-prefix controls "
          f"and {len(skips)} explicit skips; {subsets_checked} edge subsets independently enumerated.")

if __name__=="__main__":
    if len(sys.argv)!=2: sys.exit("usage: graph_spanning_trees_oracle.py PATH_TO_EXAMPLE_TSV")
    check(sys.argv[1])

