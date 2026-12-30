"""Uncompressed five-step cold recurrence. Exercise both sides of the reversal."""
from fractions import Fraction as F
from math import prod
from itertools import product
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from weights_crosscheck import bernoulli_upper,up
def recalc(path):
    n0=int(np.fromfile(path,np.int64,1)[0])
    arcs=np.fromfile(path,np.int32,n0*16,offset=32).reshape(n0,16)
    walls=np.fromfile(path,np.uint8,n0,offset=32+n0*64)
    # No identification of full histories with shorter suffixes here.
    kids={():0}
    active={():0}
    for length in range(1,5):
        active={w+(l,):int(s) for w,i in active.items() for l,s in enumerate(arcs[i]) if s>=0}
        kids.update(active)
    ids={w:i for i,w in enumerate(kids)}
    n=len(ids);assert n==23549
    wall=[];rows=[];cols=[];labels=[]
    for w,i in kids.items():
        wall.append(int(walls[i]))
        for l,dest in enumerate(arcs[i]):
            if dest<0:continue
            idx=(w+(l,))[-4:]
            assert dest==kids[idx]
            rows.append(ids[w]);cols.append(ids[idx]);labels.append(l)
    rows,cols,labels,wall=map(np.array,(rows,cols,labels,wall))
    dirs=np.array([0,0,1,-1,-1,1,1,-1])[labels%8]
    step=np.array([1,-1,0,0,1,-1,1,-1])
    M=10**7
    mats=[]
    for r,K in enumerate((60,134,70)):
        values=[]
        for j in range(16):
            k=(j%8)//2
            rate=bernoulli_upper(F(1001,15*10**6)*(K,54,16,8)[k])
            B=F(41,50)**(12,13,18,21)[k]
            values.append(up(M*F(5)**int(step[j%8])*((1-rate)*B if j<8 else rate/B)))
        ok=(dirs<=1) if r==0 else (((wall[rows]&r)>0)&(dirs<=0 if r==1 else dirs>=0))
        assert max(values)<M
        mats.append(csr_matrix((np.array(values,dtype=np.int64)[labels[ok]],(rows[ok],cols[ok])),shape=(n,n)))
    def W(x):
        assert 0<=x.min() and int(x.max())<(2**63-M*M-M)//(16*M)
        return M*M+np.maximum.reduce([z@x for z in mats])
    x=np.full(n,M,dtype=np.int64)
    for j in range(150):x=(W(x)+M-1)//M
    x=(101*x+99)//100
    delta=M*x-W(x)
    assert min(delta)>0 and x[0]==157019473
    assert F(int(x[0]),M)*(F(1,15)+F(15*134*1001,30*10**6))**2<F('.3')
    # Same physical-location genie for both designs; no use of grouped edge odds.
    # For 6 groups, h=2j and h+1 columns fit. For 24 use h columns.
    assert 6*(2*3750+1)>=12*3750+2 and 6001**2<5**12
    assert F(45013,45001)*F(6001**2,5**12)<1
    assert 3*45001*6001**7501<5*5**44999
    assert 48001<2**16 and 16*(481+23)<=24*481 and F(482*2,481*5)<1
    assert 3*481*2**481<5**480
    return dict(uncompressed_states=n,start=int(x[0]),min_slack=int(delta.min()))
def posterior():
    # Full error law of a two-by-two interior with both diagonal types.
    # E1,E2 = contacts at L. E3,E4 = contacts at R.
    edges=[1,2,4,8,3,12,5,10,9,6]
    risks=[F(1,12),F(3,19),F(1,9),F(2,13),F(1,8),F(3,10),F(1,11),F(1,4),F(1,15),F(1,16)]
    worst=F(0);count=0
    for ps in [risks,risks[::-1],[F(1,2)]*len(edges),[F(1,20)]*len(edges),[F(0)]*len(edges)]:
        table=defaultdict(lambda:[F(0),F(0)])
        erased=[4*p*(1-p) for p in ps]
        failure=F(0)
        for x in product((0,1),repeat=len(edges)):
            v=0
            for k,e in zip(x,edges):
                if k:v^=e
            table[v][x[0]^x[1]]+=prod(p if i else 1-p for p,i in zip(ps,x))
            reachable=x[0]+2*x[1]
            target=4*x[2]+8*x[3]
            for _ in range(4):
                for k,e in zip(x[4:],edges[4:]):
                    if k and e&reachable:reachable|=e
            if not reachable&target:failure+=prod(p if i else 1-p for p,i in zip(erased,x))
        vals=sorted([(abs(a-b)/(a+b),a+b) for a,b in table.values() if a+b],reverse=True)
        second=sum(p*s*s for s,p in vals)
        assert second<=failure
        q=z=F(0)
        for s,p in vals:
            q+=p;z+=p*s
            assert z*z<=q*second
            count+=1
        assert q==1;worst=max(worst,second-failure)
    return dict(graph_laws=5,endpoints=count)
