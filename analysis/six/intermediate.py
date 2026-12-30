"""Separate finite-size test. All random draws are at rounded, one-sided dyadic rates."""
import sys,os,math,time,json,hashlib,platform
from functools import lru_cache
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import scipy,scipy.sparse as sp
from scipy.stats import beta
import pymatching as pm
import stim
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
import scaling as sc
L,R=sc.L,sc.R
M=2**53

def build(d,g):
    # Three slices are enough for every signature. Repeat the bulk and move the last slice.
    n=d*(d-1)
    h=(d-1)//g
    def idx(v):
        if v==L:return n
        if v==R:return n+1
        t,r,k=v
        return (t-1)*(d-1)+(r-1)*g+k
    def shift(v,i):
        return v if v in (L,R) else (v[0]+i, *v[1:])
    folded=sc.fold(sc.geom(d,3),d,g)
    G={}
    for (u,v),abc in folded.items():
        a=min(z[0] for z in (u,v) if z[0]>0)
        for i in ([0] if a==1 else [d-3] if a==3 else range(d-2)):
            e=tuple(sorted((idx(shift(u,i)),idx(shift(v,i)))))
            assert e not in G and 0<=e[0]<n and e[0]<e[1]<=n+1
            G[e]=abc
    if d<=25:
        whole=sc.fold(sc.geom(d,d),d,g)
        assert G=={tuple(sorted((idx(u),idx(v)))):a for (u,v),a in whole.items()}
    return G

@lru_cache(None)
def one_sided(abc,p,strip):
    # bias^8 exact. For Q round fault prob up. For P round erasure prob down.
    a,b,c=abc
    t=(1-2*p)**(8*a)*(1-F(4,3)*p)**(4*b)*(1-F(16,15)*p)**c
    k=8 if strip else 4
    hi=M//2 if strip else M
    lo=0
    while hi-lo>1:
        mid=(lo+hi)//2
        if (M-(2 if strip else 1)*mid)**k*t.denominator>=t.numerator*M**k:lo=mid
        else:hi=mid
    return hi if strip else lo

def run(d,g,x,N,seed):
    t0=time.perf_counter()
    n=d*(d-1)
    assert g in (1,6) and (d-1)%12==0
    p=x/(d+1)
    G=build(d,g)
    keys=sorted(G)
    ij=np.array(keys,dtype=np.int32)
    U,V=ij.T
    rates=np.array([one_sided(G[k],p,g==6) for k in keys],dtype=np.int64)
    probs=rates/float(M)
    assert (rates>0).all()
    if g==6:
        H=pm.Matching()
        for (i,j),pr in zip(keys,probs):
            w=math.log((1-pr)/pr)
            if j>=n:H.add_boundary_edge(i,weight=w,fault_ids={0} if j==n else set())
            else:H.add_edge(i,j,weight=w)
        assert H.num_detectors==n and H.num_fault_ids==1
    rng=np.random.Generator(np.random.PCG64(seed))
    batch=max(1,min(256,2000000//len(G)))
    out=[]
    for start in range(0,N,batch):
        size=min(batch,N-start)
        z,e=np.nonzero(rng.random((size,len(keys)))<probs)
        total=size*(n+2)
        off=z.astype(np.int32)*(n+2)
        i,j=U[e]+off,V[e]+off
        if g==1:
            A=sp.csr_matrix((np.ones(len(i),np.uint8),(i,j)),shape=(total,total))
            lab=sp.csgraph.connected_components(A,directed=False)[1].reshape(size,n+2)
            ok=lab[:,n]==lab[:,n+1]
        else:
            det=(np.bincount(i,minlength=total)+np.bincount(j,minlength=total)).reshape(size,n+2).astype(np.uint8)&1
            ok=H.decode_batch(np.ascontiguousarray(det[:,:n]))[:,0]!=det[:,n]
        out.append(ok)
    obs=np.concatenate(out).astype(np.uint8)
    r=dict(d=d,g=g,x=str(x),p=str(p),seed=seed,n=N,k=int(obs.sum()),edges=len(keys),
          digest=hashlib.sha256(obs.tobytes()).hexdigest(),elapsed=round(time.perf_counter()-t0,3))
    print(d,g,N,r['k'],r['k']/N,r['elapsed'],flush=True)
    return r
