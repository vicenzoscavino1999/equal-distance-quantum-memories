"""Uniform noise radii and all-retention distance exclusions, exact rationals."""
from fractions import Fraction as F
from math import comb
import json
from pathlib import Path

def repetition(d,p):
    # Knots of minimum joint accepted error vs yield with d replicas.
    assert 0<p<F(1,2) and d>=1
    Q=C=F(0)
    curve=[(Q,C)]
    for j in range(d//2+1):
        count=comb(d,j)//(2 if 2*j==d else 1)
        u=p**j*(1-p)**(d-j)
        v=p**(d-j)*(1-p)**j
        Q+=count*(u+v)
        C+=count*v
        curve.append((Q,C))
    assert Q==1
    return curve

def cost(curve,q):
    assert 0<q<=1
    for (x,y),(z,v) in zip(curve,curve[1:]):
        if q<=z:
            return y+(q-x)*(v-y)/(z-x)
    raise AssertionError

def uniform(A,G):
    # At q=0 both curves vanish. Check each positive genie knot.
    return all(cost(A,q)<v for q,v in G[1:])

def ceiling(d,b):
    D=min(d,b+1)
    assert D>=3
    M=D*d**(D-1)
    assert comb(D,D-1)*d**(D-1)==M
    for k in range(1,D-1):assert 2*comb(D,k)*d**k<M
    assert 2*D<M
    return F(1,M)

def family(d,b,r):
    # The benchmark transmits D-1 whole layers, ignoring any spare bits.
    D=min(b+1,d)
    u=(1-(1-2*r)**d)/2
    A=repetition(D,u)
    lo={'all_yields':1,'90%':1,'100%':1}
    for k in range(1,D):
        G=repetition(k,r)
        ok=uniform(A,G)
        # Independent check on both sets of knots.
        assert ok==all(cost(A,q)<cost(G,q) for q,_ in A[1:]+G[1:])
        if ok:lo['all_yields']=k+1
        for q,tag in [(F(9,10),'90%'),(F(1),'100%')]:
            if cost(A,q)<cost(G,q):lo[tag]=k+1
    if r<ceiling(d,b):assert lo['all_yields']>=D-1
    return dict(d=d,b=b,D=D,r=str(r),lower_distance=lo,radius=str(ceiling(d,b)))

def verify():
    # Enumerate all pairs x and x+v to verify the genie for a six-site model.
    for n in range(2,8):
        p=F(1,20)
        probs=[p**x.bit_count()*(1-p)**(n-x.bit_count()) for x in range(1<<n)]
        for v in range(1,1<<n):
            a={}
            for x,xp in enumerate(probs):
                if x>(x^v):continue
                yp=probs[x^v]
                e=min(xp,yp)/(xp+yp)
                a[e]=a.get(e,0)+xp+yp
            q=w=F(0);obt=[(q,w)]
            for k,m in sorted(a.items()):
                q+=m;w+=k*m
                obt.append((q,w))
            assert obt==repetition(v.bit_count(),p)
    for d in range(3,14):
        for b in range(2,d):
            r=ceiling(d,b)*F(999,1000)
            A=repetition(b+1,(1-(1-2*r)**d)/2)
            assert uniform(A,repetition(b-1,r))
    return [family(d,b,r) for d,b in [(3,2),(5,3),(5,4),(7,6),(9,8),(13,12),(25,24)]
            for r in [F(1,1000),F(1,500),F(1,200)]]

if __name__=='__main__':
    out=verify()
    for r in out:print(r)
