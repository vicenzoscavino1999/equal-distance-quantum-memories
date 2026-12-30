"""Optimal retained-record error with a temporal cut oracle. Full yield only."""
import ctypes as ct
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import json,sys,os
import numpy as np

HERE=Path(__file__).resolve().parent
S=1<<52

def edges(mc,h=24,T=25):
    count=mc.model(25,h,1)
    # Eighth power of the edge bias from independent channel factors.
    exps=defaultdict(lambda:[0,0,0])
    for (kind,key),n in count.items():
        exps[key][{1:0,4:1,16:2}[kind]]=n
    memo={}
    q=np.zeros((2+4*h,T),dtype=np.uint64)
    for key,X in exps.items():
        a,b,c=X
        if tuple(X) not in memo:
            z=F(249,250)**(8*a)*F(374,375)**(4*b)*F(1871,1875)**c
            # Return the largest dyadic probability not exceeding the true one.
            p=int(S*(1-float(z)**.125)/2)
            while F(S-2*p,S)**8<z:p-=1
            while F(S-2*p-2,S)**8>=z:p+=1
            assert 0<p<S//2 and F(S-2*p,S)**8>=z>F(S-2*p-2,S)**8
            memo[tuple(X)]=p
        inds=[(i%h,i//h) for i in range(T*h) if (key>>i)&1]
        label=key>>(T*h)
        if len(inds)==1:
            y,t=inds[0]
            assert y==(0 if label else h-1)
            r=0 if label else 1
        else:
            assert label==0
            (y,t),(x,u)=sorted(inds)
            if x==y:
                assert u==t+1
                r=2+4*y
            else:
                assert x==y+1 and abs(u-t)<=1
                r=2+4*y+{0:1,-1:2,1:3}[u-t]
        assert q[r,t]==0
        q[r,t]=memo[tuple(X)]
    assert np.count_nonzero(q)==2*T+h*(T-1)+(h-1)*(3*T-2)
    return q

def piece(q,a,b):
    p=q[:,a:b].copy()
    p[2::4,-1]=0  # vertical
    p[4::4,0]=0   # backward diagonal
    p[5::4,-1]=0  # forward diagonal
    return p

def solver():
    native=ct.CDLL(str(HERE/('strip.dll' if sys.platform=='win32' else 'strip.so')))
    fn=native.contract
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,arr,arr]
    fn.restype=None
    return fn

def trial(q,parts,n,seed,threads=6,batch=128):
    assert sum(parts)==q.shape[1]
    h=(q.shape[0]-2)//4
    fn=solver()
    rng=np.random.default_rng(seed)
    data=np.empty((n,len(parts)))
    start=0
    for j,w in enumerate(parts):
        p=piece(q,start,start+w)
        start+=w
        for i in range(0,n,batch):
            m=min(n-i,batch)
            flip=rng.integers(S,size=(m,*p.shape),dtype=np.uint64)<p
            a=np.where(flip,S-p,p).astype(float)/S
            row=np.empty(m)
            fn(w,h,m,threads,a,row)
            assert np.isfinite(row).all() and row.min()>=0 and row.max()<=.5
            data[i:i+m,j]=row
    v=(1-np.prod(1-2*data,axis=1))/2
    return v,data
