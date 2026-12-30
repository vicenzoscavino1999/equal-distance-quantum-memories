"""Exact small circuits, independent law calculation and deliberate negative controls."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from circuit import circuit, physical, make_bins, latent, crosscheck_dem, standard
from bounds import (entropy, physical_rate, binary_entropy, latent_rate_interval,
                    interval, rate_interval, weighted_sum, UNIT)

def exact_convolution(n,loc):
    """One categorical random variable per physical site. Maintain a common denominator."""
    w=[1]+[0]*((1<<n)-1)
    d=1
    for effects,reps in loc.items():
        q=len(effects)+1
        a=Counter(effects)
        a[0]+=499*(q-1)
        for _ in range(reps):
            out=[0]*len(w)
            for e,m in a.items():
                for i,v in enumerate(w):
                    if v: out[i^e]+=m*v
            w=out
            d*=500*(q-1)
    assert sum(w)==d
    return w

def check_characters(w,loc):
    """Compare all frequencies using the analytical one-site character law.
    After omitting identity, the alphabet of a depolarizer has q-1 generators.
    """
    A=w[:]
    step=1
    while step<len(A):
        for i in range(len(A)):
            if not i & step:
                j=i|step
                A[i],A[j]=A[i]+A[j],A[i]-A[j]
        step*=2
    total=A[0]
    sizes=Counter()
    multiplicities=Counter()
    for effects,n in loc.items():
        q=len(effects)+1
        sizes[q]+=n
        for b in effects: multiplicities[q,b]+=n
    for mask,c in enumerate(A):
        expected=1
        active=Counter()
        for (q,b),count in multiplicities.items():
            if (mask&b).bit_count()%2: active[q]+=count
        for q,num in sizes.items():
            k,res=divmod(2*active[q],q)
            assert res==0 and 0<=k<=num
            D=500*(q-1)
            expected*=(D-q)**k*D**(num-k)
        assert c==expected
    assert total==sum(w)

def check_prefixes(w,rates):
    total=0
    while len(w)>1:
        # S_0 is the least significant detector. Remove the final detector first.
        k=len(w)//2
        r=rates[k.bit_length()-1]
        short=[]
        for a,b in zip(w[:k],w[k:]):
            assert a+b>0 and min(a,b)*r.denominator >= (a+b)*r.numerator
            short.append(a+b)
            total+=1
        w=short
    return total

def small(d,T):
    c=circuit(d,T)
    n,loc,_,_=physical(c,T)
    rows,edges,marg=make_bins(n,loc)
    rates=[physical_rate(tuple(sorted(row.items()))) for row in rows]
    a=weighted_sum(Counter(map(latent,rows)),lambda abc:binary_entropy(latent_rate_interval(abc)))
    b=weighted_sum(Counter(rates),lambda r:binary_entropy(rate_interval(r)))
    u=weighted_sum(Counter(map(standard,marg)),lambda abc:binary_entropy(latent_rate_interval(abc)))
    dem,_=crosscheck_dem(c,T,n,edges)
    assert abs(dem-a[0]/UNIT)<1e-10
    w=exact_convolution(n,loc)
    check_characters(w,loc)
    exact=entropy(w)
    assert a[1]<=b[0]<=b[1]<exact[0]<=exact[1]<u[0]
    prefixes=check_prefixes(w,rates)
    return dict(d=d,T=T,N=n,words=len(w),prefixes=prefixes,latent=interval(a),
                physical=interval(b),true_entropy=interval(exact),sum_marginals=interval(u))

def adversarial():
    """Search all length-3 histories of two depolarizers and a binary flip.
    Each 3 x 2 transfer has arbitrary columns, including zero and duplicates.
    First two sites are exchangeable. Testing all labelled columns covers all orders.
    """
    masks=range(8)
    maps=list(product(masks,repeat=2))
    cases=prefixes=0
    for h,(a,b) in enumerate(maps):
        for c,d in maps[h:]:
            for e in masks:
                loc=Counter([tuple(sorted([a,b,a^b])),tuple(sorted([c,d,c^d])),(e,)])
                rows,_,_=make_bins(3,loc)
                rates=[physical_rate(tuple(row.items())) for row in rows]
                w=exact_convolution(3,loc)
                for i in (2,1,0):
                    k=1<<i
                    r=rates[i]
                    for x,y in zip(w[:k],w[k:]):
                        if x+y:
                            assert min(x,y)*r.denominator >= (x+y)*r.numerator
                            prefixes+=1
                    w=[x+y for x,y in zip(w[:k],w[k:])]
                cases+=1
    assert cases==16640
    # For an exclusive 1-qubit depolarization with X and Y flipping, the true
    # flip probability is 2p/3. Treating the two p/3 indicators as independent
    # gives the wrong rate. Two different correlated sites can even cancel.
    p=F(1,500)
    assert 2*(p/3)*(1-p/3)!=2*p/3
    # Factorizing the entire Pauli alphabet beyond the completely mixed point
    # would require a negative even power of a real bias.
    assert 1-F(4,3)*F(4,5)<0
    # Independent sites, one flipping signature (1,1): summing marginals overcounts.
    assert entropy([499,0,0,1])==entropy([499,1])
    # Two identical random causes, falsely treated as independent: no random output.
    assert entropy([500,0])==(0,0) and 2*p*(1-p)>0
    # Taking independent X and Z components with the correct marginals can
    # overstate the entropy of one depolarizing site.
    joint=entropy([1497,1,1,1])
    marginal=entropy([1498,2])
    assert joint[1]<2*marginal[0]
    # Choosing a different order because of an outcome is not a fixed permutation.
    # For two fresh fair bits, sorting 01 and 10 together destroys information.
    assert entropy([1,2,1])[1] < entropy([1,1,1,1])[0]
    return dict(assignments=cases,positive_prefixes=prefixes,
                wrong_independent_flip=str(2*(p/3)*(1-p/3)),true_flip=str(2*p/3),
                entropy_one_depolarizing_site=interval(joint),
                entropy_falsely_independent_components=interval((2*marginal[0],2*marginal[1])))
