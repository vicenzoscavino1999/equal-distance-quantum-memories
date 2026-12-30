"""Finite strip certificate. Uses the monotone-pairing test of Sec. S3."""
from pathlib import Path
import sys,os,time,math,json
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
import path_certificate as pc

def gen(limit):
    start=time.perf_counter()
    # Short histories need both the actual prefix and its allowed successors.
    initial=(((0, 0),),set(),(),pc.ZERO)
    states=[initial]
    ids={():0}
    for _ in range(limit-2):
        states=[n for v in states for n in pc.extend(v)]
        for v in states:
            ids[v[2]]=len(ids)
    n=len(ids)
    trans=np.full((n,16),-1,dtype=np.int32)
    walls=np.zeros(n,dtype=np.uint8)
    def mask(v):
        path=v[0]
        return int(all(t<=path[-1][1] for i,t in path))+2*int(all(t>=path[-1][1] for i,t in path))
    def rec(v):
        i=ids[v[2]]
        walls[i]=mask(v)
        if len(v[2])==limit-2:return
        for u in pc.extend(v):
            trans[i,u[2][-1]]=ids[u[2]]
            rec(u)
    rec(initial)
    # A state with (limit-1) letters can be identified with its suffix
    # if both one-step menus agree. Its continuation after a step drops
    # the oldest letter anyway. Relaxing the time-wall test is optional.
    forbid=[];fallback=[];more=[]
    size=n
    nraw=arcs=0
    for s in states:
        i=ids[s[2]]
        for u in pc.extend(s):
            nraw+=1
            k=ids[u[2][1:]]
            bits=0
            for a in pc.extend(u):bits |= 1<<a[2][-1]
            arcs+=bits.bit_count()
            assert (bits & (bits>>8))==(bits&255)
            # The suffix has one extension of type E per unvisited neighbor,
            # plus admissible C extensions. Check after constructing all rows.
            trans[i,u[2][-1]]=size
            forbid.append(bits);fallback.append(k);more.append(mask(u))
            size+=1
        if (i+1)%40000==0:print('states',i,'elapsed',time.perf_counter()-start,flush=True)
    f=np.array(fallback,dtype=np.int32)
    a=np.array(forbid,dtype=np.uint16)
    r=np.array(more,dtype=np.uint8)
    bits=(1<<np.arange(16,dtype=np.uint16))
    base_m=((trans>=0).astype(np.uint16)@bits)[f]
    assert np.all((base_m & a)==a)
    need=(base_m!=a)|(walls[f]!=r)
    k=int(need.sum())
    idx=np.r_[np.arange(n,dtype=np.int32),np.where(need,n+np.cumsum(need,dtype=np.int32)-1,f),-1]
    trans=idx[trans]
    row=trans[f[need],:]
    row[(a[need,None]&bits)==0]=-1
    t=np.r_[trans,row].astype(np.int32)
    w=np.r_[walls,r[need]]
    assert t.max()+1==len(w)==k+n and t.min()==-1
    print('states',n,nraw,arcs,len(w),int((t>=0).sum()),flush=True)
    return t,w,[n,nraw,arcs]
