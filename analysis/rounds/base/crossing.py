"""Exact small-noise comparison on the 25-round circuit. See note, pp. 5-6."""
from collections import defaultdict
from fractions import Fraction as F
from math import comb
from pathlib import Path
import json
import geometry_controls as gc

def slopes(h, g):
    # Before XOR-merging, a signature with multiplicity m in a depolarizing
    # channel of Pauli group size op contributes slope m/(op-1).
    num=25*h*g
    edges=defaultdict(F)
    coarsened=defaultdict(F)
    cnt=gc.model(25,h,g)
    assert gc.distance(cnt,num)==h+1
    for (op,key),mult in cnt.items():
        assert op in (1,4,16)
        m=F(mult,max(1,op-1))
        label=key>>num
        ends=[i for i in range(num) if (key>>i)&1]
        if len(ends)==1:
            ends.append(-2 if label else -1)
        else:
            assert len(ends)==2 and not label
        edges[tuple(sorted(ends))]+=m
        if g==1:
            i,j=sorted(t%h if t>=0 else (-1 if t==-2 else h) for t in ends)
            if i!=j:
                assert j==i+1
                coarsened[j]+=m
    return edges,coarsened

def verify():
    p=F(12,10**6)
    P,s=slopes(24,1)
    Q,_=slopes(8,3)
    assert len(P)==2305 and len(Q)==3345
    assert s=={j:(1440 if j in (0,24) else F(5320,3)) for j in range(25)}
    # Each coarsened cut flip rate <= sum of the rates of the independent factors.
    assert max(s.values())/(1-F(4,3)*p)<1774
    path=[-2,*range(576,600,3),-1]
    lam=[Q[tuple(sorted((i,j)))] for i,j in zip(path,path[1:])]
    assert len(lam)==9 and min(lam)==39 and max(lam)==F(661,15)
    assert all(a*(1-a*p)>38 for a in lam)
    assert 38*p<1774*p<F(1,2) and (1-38*p)**9>F(1,2)
    ratios=[]
    for j in range(5):
        k=5+2*j
        t=26-k
        assert (k>j+1 and t>9-j)
        if j<4:
            rej=2*comb(25,k)*(1774*p)**k/(comb(9,j+1)*(38*p)**(j+1))
            assert 0<rej<F(666,1000)
        else:
            assert t==k==13
            rej=None
        err=2*comb(25,t)*(1774*p)**t/(comb(9,j)*(38*p)**(9-j))
        assert 0<err<F(773,1000)
        ratios.append(dict(j=j,k=k,t=t,rejection=str(rej) if rej else None,accepted_error=str(err)))
    # Additional exact test of both piecewise-linear frontiers at the endpoint.
    from distance_floor import uniform, repetition
    assert uniform(repetition(25,1774*p),repetition(9,38*p))
    uniform_radius=F(15,25*26610**24)
    assert uniform_radius<p
    return dict(max_noise_pair=str(p),max_noise_class=str(uniform_radius),
                full_cut_slopes=[str(s[j]) for j in range(25)],path=path,
                path_slopes=[str(v) for v in lam],ratios=ratios)

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
