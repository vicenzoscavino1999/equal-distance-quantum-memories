"""Propagate single-site faults by the Clifford rules without Stim region or DEM routines."""
from pathlib import Path
import json,math,hashlib,sys,os,itertools
from collections import Counter,defaultdict,deque
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import stim
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'base'
sys.path.append(str(BASE))
spec=json.loads((HERE/'design.json').read_text())
S=2**52
def save(name,obj):
    (HERE/(name+'.json')).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf8')
def circuit():
    c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=25,rounds=25,
        after_clifford_depolarization=.002,after_reset_flip_probability=.002,before_measure_flip_probability=.002,before_round_data_depolarization=.002)
    assert hashlib.sha256(str(c).encode()).hexdigest()==json.loads((BASE/'data'/'curve.json').read_text())['hashes']['stim']
    return c
def direct(visit=None):
    c=circuit()
    ops=[]
    # Keep the checks that start at the first readout layer. Construct changes
    # of the measurement record first and fold the final readout by XOR.
    defs=[];logical=[];n=0
    for op in c.flattened():
        a=op.name
        t=[x.value for x in op.targets_copy()]
        if a in ('TICK','QUBIT_COORDS'):continue
        if a=='DETECTOR':
            defs.append((tuple(map(int,op.gate_args_copy())),[n+x for x in t]));continue
        if a=='OBSERVABLE_INCLUDE':
            logical.extend(n+x for x in t);continue
        if a in ('DEPOLARIZE1','DEPOLARIZE2','X_ERROR'):assert op.gate_args_copy()==[.002]
        ops.append((a,t,n))
        if a in ('MR','M'):n+=len(t)
    assert n==16225
    rows=sorted({y for (x,y,z),_ in defs if not z})
    checkpos=sorted((y,x) for (x,y,z),_ in defs if not z)
    assert len(set(checkpos))==len(checkpos)==312 and len(rows)==24
    labs={s:i for i,s in enumerate(checkpos)}
    mask=[0]*n
    for j in logical:mask[j]^=1<<7800
    for (x,y,z),which in defs:
        if (y,x) in labs:
            for j in which:mask[j]^=1<<(312*min(24,z)+labs[y,x])
    X=[0]*c.num_qubits;Z=X.copy()
    count=Counter();sites=Counter()
    for a,t,m in reversed(ops):
        if a in ('M','MR'):
            for i,q in enumerate(t):
                assert a=='MR' or X[q]==Z[q]==0
                X[q]=mask[m+i];Z[q]=0
        elif a=='R':
            for q in t:X[q]=Z[q]=0
        elif a=='H':
            for q in t:X[q],Z[q]=Z[q],X[q]
        elif a=='CX':
            for u,v in zip(t[::2],t[1::2]):
                X[u]^=X[v];Z[v]^=Z[u]
        elif a=='X_ERROR':
            sites[1]+=len(t)
            for i in t:
                if visit is not None: visit(2,(X[i],))
                count[1,X[i]]+=1
        elif a=='DEPOLARIZE1':
            sites[4]+=len(t)
            for i in t:
                if visit is not None: visit(4,(X[i],Z[i]))
                for bit in [X[i],Z[i],X[i]^Z[i]]:count[4,bit]+=1
        elif a=='DEPOLARIZE2':
            sites[16]+=len(t)//2
            for u,v in zip(t[::2],t[1::2]):
                if visit is not None: visit(16,(X[u],Z[u],X[v],Z[v]))
                for i,b in enumerate([0,X[u],Z[u],X[u]^Z[u]]):
                    for j,d in enumerate([0,X[v],Z[v],X[v]^Z[v]]):
                        if i or j:count[16,b^d]+=1
        else:raise RuntimeError(a)
    assert not any(X+Z)
    assert sum(count.values())==sum(sites[i]*max(i-1,1) for i in sites)
    if __name__=='__main__':print('Locations',sites,'alternatives',sum(count.values()),'invisible single Paulis without mark',sum(count[k,0] for k in sites))
    return Counter({k:n for k,n in count.items() if k[1]})
def intervals(layout):
    ret=[];i=0
    for g in layout:
        ret.extend(i+(a*g)//13 for a in range(13));i+=g
    ret.extend([-1]*(312-len(ret)))
    return [c+j*i if c!=-1 else c for j in range(25) for c in ret]
def endpoints(raw):
    ed=defaultdict(lambda:[0,0,0])
    for (typ,b),n in raw.items():
        I=[]
        while b:
            t=b&(-b);I.append(t.bit_length()-1);b-=t
        assert len(I) in (1,2) and I[0]!=7800
        if len(I)==1:I.append(-1)
        elif I[1]==7800:I[1]=-2
        ed[tuple(sorted(I))][(1,4,16).index(typ)]+=n
    return {key:tuple(ed[key]) for key in sorted(ed)}
def compress(ed,layout):
    img=intervals(layout)+[-2,-1]
    h=defaultdict(lambda:[0,0,0])
    for (u,v),mult in ed.items():
        a,b=sorted((img[u],img[v]))
        if a==b:continue
        assert b>=0
        row=h[a,b]
        for j in range(3):row[j]+=mult[j]
    return {key:tuple(h[key]) for key in sorted(h)}
def stats(ed,b):
    adj=defaultdict(set)
    for i,j in ed:adj[i].add(j);adj[j].add(i)
    def dist(u):
        d={u:0};q=deque([u])
        while q:
            p=q.popleft()
            for w in adj[p]:
                if w not in d:d[w]=1+d[p];q.append(w)
        return d
    a=dist(-2);b2=dist(-1)
    assert len(a)==len(b2)==b+2
    return a[-1],a,b2
def tocnt(ed,b):
    rep=Counter()
    for (u,v),x in ed.items():
        code=(1<<v)^(1<<u if u>=0 else (1<<b if u==-2 else 0))
        for j,m in zip((1,4,16),x):
            if m:rep[j,code]+=m
    return rep
@lru_cache(None)
def rate(specs):
    # Root isolation with integers, independent of the probability routine.
    a,b,c=specs
    A=249**(8*a)*374**(4*b)*1871**c*S**8
    B=250**(8*a)*375**(4*b)*1875**c
    lo,hi=0,S//2
    while hi-lo>1:
        m=(lo+hi)//2
        if (S-2*m)**8*B>=A:lo=m
        else:hi=m
    assert (S-2*lo)**8*B>=A>(S-2*hi)**8*B
    return lo
def lam(abc):
    a,b,c=abc
    return F(15*a+5*b+c,15)
def verify():
    import geometry_controls as g
    raw=direct()
    assert raw==g.model(25,24,13)
    ed=endpoints(raw)
    assert tocnt(ed,7800)==raw
    geom={}
    for h,k in [(24,13),(24,1),(8,3)]:
        x=compress(ed,[k]*h);n=25*h*k
        assert tocnt(x,n)==g.model(25,h,k)
        depth,_,_=stats(x,n)
        assert depth==h+1
        geom[str((h,k))]=[len(x),depth,min(map(rate,x.values()))/S,max(map(rate,x.values()))/S]
    final={(i-7488 if i>=0 else i,j-7488) for i,j in ed if j>=7488 and (i<0 or i>=7488)}
    ell,alpha,beta=stats(final,312)
    assert ell==25 and len(final)==889
    assert all(alpha[i]+beta[i]==25 and alpha[i]==i//13+1 for i in range(312))
    assert all((13*j+i,13*j+i+1) in final for j in range(24) for i in range(12))
    P=compress(ed,[1]*24);Q=compress(ed,[3]*8)
    cut=Counter();slope=Counter()
    for (i,j),abc in P.items():
        a,b=sorted([i%24 if i>=0 else (-1 if i==-2 else 24), j%24])
        if a!=b:
            assert b-a==1
            slope[b]+=lam(abc)
        if i>=0 and i//24<12<=j//24:cut['time' if a==b else 'diagonal']+=1
    assert list(map(slope.__getitem__,range(25)))==[1440]+[F(5320,3)]*23+[1440]
    path=[-2,*range(576,600,3),-1]
    weights=[lam(Q[tuple(sorted(e))]) for e in zip(path,path[1:])]
    assert min(weights)==39 and max(weights)==F(661,15)
    assert cut==dict(time=24,diagonal=46)
    print('Geometry',geom,cut,weights)
    save('physical_results',dict(geom=geom,cut=cut,unique_terms=len(raw),nodes_on_shortest=312,last_edges=len(final),Qslopes=[str(u) for u in weights]))
if __name__=='__main__':verify()
