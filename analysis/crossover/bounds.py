"""Optimal-risk brackets for d=T=25 under circuit noise (combined final readout)."""
import os
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import json,sys,time,math,hashlib
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import pymatching as pm
ROUNDS=Path(__file__).resolve().parents[1]/'rounds'
sys.path[1:1]=[str(ROUNDS/'base'),str(ROUNDS/'estimates')]
import geometry_controls as gm
import strips
import check_strip as cs
import surface_mc as mc
S=1<<52
layouts={'P':(24,1),'Q':(8,3)}

@lru_cache(None)
def weights(name):
    h,g=layouts[name]
    raw=gm.model(25,h,g)
    data={}
    for (k,v),n in raw.items():
        u=v&((1<<600)-1)
        tag=v>>600
        vv=[j for j in range(600) if (u>>j)&1]
        if len(vv)==1:
            vv.insert(0,-1-tag)
        else:assert len(vv)==2 and tag==0
        pair=tuple(vv)
        data.setdefault(pair,[0,0,0])[(1,4,16).index(k)]=n
    assert gm.distance(raw,600)==h+1
    assert len(data)=={'P':2305,'Q':3345}[name]
    return {k:tuple(data[k]) for k in sorted(data)}

@lru_cache(None)
def rate(p,factors):
    a,b,c=factors
    z=(1-2*p)**(8*a)*(1-4*p/3)**(4*b)*(1-16*p/15)**c
    A=z.numerator*S**8
    B=z.denominator
    lo,hi=0,S//2
    while hi-lo>1:
        m=(lo+hi)//2
        if (S-2*m)**8*B>=A:lo=m
        else:hi=m
    assert 0<lo<S//2 and (S-2*lo)**8*B>=A>(S-2*hi)**8*B
    return lo

@lru_cache(None)
def rates(name,p):
    assert isinstance(p,F)
    return {e:rate(p,v) for e,v in weights(name).items()}

def dem_check(name,p):
    ed=rates(name,p)
    m=mc.projected(*mc.memory(25,25,float(p)),*layouts[name],1)[-1]
    ref={}
    for u,v,d in m.edges():
        if v is None:u,v=(-2 if d['fault_ids'] else -1),u
        else:assert not d['fault_ids']
        pair=tuple(sorted((int(u),int(v))))
        assert pair not in ref
        ref[pair]=1/(1+math.exp(d['weight']))
    assert ref.keys()==ed.keys()
    err=max(abs(ref[k]-ed[k]/S) for k in ed)
    assert err<1e-12
    return err

def draw(ed,n,rng):
    prob=np.array(list(ed.values()),np.uint64)
    u,v=np.array(list(ed)).T
    u=u.copy()
    u[u==-2]=600
    u[u==-1]=601
    rr,ee=np.nonzero(rng.integers(S,size=(n,len(v)),dtype=np.uint64)<prob)
    x=np.zeros((n,602),np.uint8)
    np.bitwise_xor.at(x,(rr,u[ee]),1)
    np.bitwise_xor.at(x,(rr,v[ee]),1)
    return x

def matching(name,p,n,seed):
    ed=rates(name,p)
    M=pm.Matching()
    for (u,v),z in ed.items():
        w=math.log((S-z)/z)
        if u<0: M.add_boundary_edge(v,fault_ids={0} if u==-2 else set(),weight=w)
        else:M.add_edge(u,v,weight=w)
    assert M.num_edges==len(ed) and M.num_fault_ids==1 and M.num_detectors==600
    rng=np.random.Generator(np.random.Philox(seed))
    mistakes=np.empty(n,bool)
    for i in range(0,n,500):
        records=draw(ed,min(500,n-i),rng)
        pred=M.decode_batch(np.ascontiguousarray(records[:,:600]))[:,0]
        mistakes[i:i+len(records)]=pred!=records[:,600]
    return mistakes

def blocks(name,p,parts):
    h,g=layouts[name]
    assert sum(parts)==25
    ed=rates(name,p)
    used=set()
    for group in range(g):
        start=0
        for width in parts:
            m=1<<(h*width)
            q=np.zeros((2+4*h,width),np.uint64)
            for ij,mask in cs.topology(h,width):
                pair=[]
                if mask&m:pair.append(-2)
                mask%=m
                while mask:
                    j=(mask&-mask).bit_length()-1
                    y,t=divmod(j,width)
                    pair.append(24*(t+start)+y*g+group)
                    mask&=mask-1
                if len(pair)==1:pair.append(-1)
                uv=tuple(sorted(pair))
                assert len(pair)==2 and uv not in used
                used.add(uv)
                q[ij]=ed[uv]
            yield group,start,width,q
            start+=width
    t=np.repeat(np.arange(len(parts)),parts)
    assert used=={(u,v) for u,v in ed if u<0 or (u%g==v%g and t[u//24]==t[v//24])}

def oracle(name,p,parts,n,seed,threads=6,echo=False):
    fn=strips.solver()
    rng=np.random.Generator(np.random.Philox(seed))
    h,g=layouts[name]
    risks=np.empty((n,len(parts)*g))
    start=time.monotonic()
    for j,(group,offset,width,q) in enumerate(blocks(name,p,parts)):
        for i in range(0,n,256):
            m=min(n-i,256)
            f=rng.integers(S,size=(m,*q.shape),dtype=np.uint64)<q
            a=np.where(f,S-q,q).astype(float)/S
            row=np.empty(m)
            fn(width,h,m,threads,a,row)
            assert np.isfinite(row).all() and row.min()>=0 and row.max()<=.5
            risks[i:i+m,j]=row
        if echo:print(group,offset,width,'mean',risks[:,j].mean(),'elapsed',round(time.monotonic()-start,3),flush=True)
    z=(1-np.prod(1-2*risks,axis=1))/2
    return z,risks
