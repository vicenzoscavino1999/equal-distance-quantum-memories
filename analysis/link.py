"""Finite patch comparison at up to 24 parities per round (Table S4 and Sec. S5).

Run with --check to repeat the ideal optimization and all 6,000,000 circuit
shots. The default verifies the ideal calculation and reaggregates the saved
circuit counts. The two models share only the communication budget.
"""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
import surface_mc as mc

FILE = Path(__file__).with_suffix(".json")
r=Q(1,200)
qs=Q(1),Q(9,10)
N=500_000
PLAN=[(d,p,i,626120000+1000*d+p*10+i) for p,num in [(10,4),(15,1),(20,1)]
      for i in range(num) for d in (7,13)]


def columns(h,s):
    g=len(s)
    d=2*sum(s)-1
    assert 1<=h<d
    lab=[j for j,width in enumerate(s) for _ in range(width)]
    def a(i,x):
        return 0 if not 0<=i<h else 1<<(i*g+lab[(x+i%2)//2])
    return [a(i-1,x)^a(i,x)^((1<<(h*g)) if i==0 else 0)
            for i in range(h+1) for x in range(d)]

def parts(n,g):
    if g==1:
        yield (n,)
    else:
        for k in range(1,n-g+2):
            for suff in parts(n-k,g-1):
                yield (k,)+suff


def vertical(h,j,g):
    top=1<<(g*h)
    return [(top if i==0 else 1<<((i-1)*g+j))^(1<<(i*g+j) if i<h else 0) for i in range(h+1)]

def check_extra(h,s):
    # Each widening adds two copies of every edge of one vertical path.
    c=Counter(columns(h,s))
    for j in range(len(s)):
        u=list(s)
        u[j]+=1
        assert Counter(columns(h,u))==c+Counter(2*vertical(h,j,len(s)))

@lru_cache(None)
def chain(v,m):
    # Word and its complement are indistinguishable.
    p=(1-(1-2*r)**m)/2
    cells=[]
    for j in range(v//2+1):
        a=p**j*(1-p)**(v-j)
        b=p**(v-j)*(1-p)**j
        cells.append((b/(a+b),comb(v,j)*(a+b)/(2 if j*2==v else 1)))
    assert sum(w for _,w in cells)==1
    out=[]
    for q in qs:
        left=q
        loss=0
        for f,w in sorted(cells):
            use=min(left,w);left-=use;loss+=use*f
        assert left==0
        out.append(loss/q)
    return tuple(out)

def model(h,s):
    k=h*len(s)
    cols=Counter(columns(h,s))
    # Rotate the logical bit to the low position, grow the vector one bit at a time.
    masses=np.array([1.,0.])
    assert len(cols)<=50
    for key,count in sorted(cols.items(),key=lambda z:z[0]%(1<<k)):
        mask=((key%(1<<k))<<1)+(key>>k)
        odd=(1-(1-2*r)**count)/2
        a,b=float(1-odd),float(odd)
        assert a>=b>=.005
        n=len(masses)
        if mask>=n:
            assert mask<2*n
            z=np.empty(2*n)
            np.multiply(masses,a,out=z[:n])
            low=mask^n
            if low:np.multiply(masses[np.arange(n,dtype=np.int32)^low],b,out=z[n:])
            else:np.multiply(masses,b,out=z[n:])
            masses=z
        else:
            assert n//2<=mask<n
            m=n//2
            low=mask^m
            u,v=masses[:m],masses[m:]
            if low:
                ix=np.arange(m,dtype=np.int32)^low
                tmp=u*a+v[ix]*b
                v[:]=v*a+u[ix]*b
                del ix
            else:
                tmp=u*a+v*b
                v[:]=v*a+u*b
            u[:]=tmp
            del tmp,u,v
    assert len(masses)==1<<(k+1)
    assert abs(masses.sum()-1.)<1e-12 and masses.min()>1e-120
    x,y=masses[::2],masses[1::2]
    return np.minimum(x,y),x+y

# Binary64. Every positive term has at most 50 factors of at least .005.
# Using nearest rational conversion, each update adds <=3 roundings along
# a summand. Sums over <= 2**24 positive terms and each mass product are
# enclosed with relative slack 1e-8 (gamma_{2**24+160} < 2e-9).
# q Rq >= sum min(e_i,t w_i) - (1-q)t for any t (exact normalisation).
def prove(h,s,partial):
    e,w=model(h,s)
    delta=Q(1,10**8)
    full=Q(float(e.sum()))
    partial_bound=Q(0)
    if partial:
        for j in range(46,53):
            lam=Q(1,2**j)
            t=Q(float(np.minimum(e,w*float(lam)).sum()))
            partial_bound=max(partial_bound,((1-delta)*t-lam/10)/qs[1])
    more=sorted_check(e,w) if h==12 and s==(4,3) else None
    return full*(1-delta),full*(1+delta),partial_bound,more

# Additional check of the actual optimal risk at h=12,g=2 at 90% retention.
# The lower bound is a feasible multiplier in the tail integral dual.
# The upper bound uses a concrete fractional keep set guaranteed to overshoot q.
def sorted_check(e,w):
    score=e/w
    order=np.argsort(score)
    w=w[order]
    e=e[order]
    ratio=score[order]
    cum=np.cumsum(w)
    assert abs(cum[-1]-1)<1e-8
    q=Q(9,10)
    slack=Q(1,10**8)
    i=np.searchsorted(cum,0.9)
    t=Q(float(ratio[i]))
    v=Q(float(np.minimum(e,w*float(t)).sum()))
    lo=((1-slack)*v-(1-q)*t)/q
    j=np.searchsorted(cum,0.90000002)
    prev=Q(float(cum[j-1]))
    rem=max(Q(0),q/(1-slack)-prev)
    theta=rem/Q(float(w[j]))
    if theta>1:theta=1
    assert (prev+theta*Q(float(w[j])))*(1-slack)>=q
    hi=(1+slack)*(Q(float(e[:j].sum()))+theta*Q(float(e[j])))/q
    assert lo>0 and hi>=lo and hi/lo<1.0001
    return lo,hi

def limit(value,upper=False):
    """Round outward at 36 decimal places, after all rational comparisons."""
    if value is None:
        return None
    z=value*10**36
    scaled=(z.numerator+(z.denominator-1 if upper else 0))//z.denominator
    return f"{scaled//10**36}.{scaled%10**36:036d}"


def ideal():
    layouts=[]
    for h in range(1,25):
        for g in range(1,24//h+1):
            n=max(g,(h+3)//2)
            for s in parts(n,g):
                check_extra(h,s)
                m=2*max(s)-1
                bounds=chain(h+1,m)
                layouts.append((h,s,bounds))
    assert len(layouts)==128
    row=[min((a[i],h,s) for h,s,a in layouts if len(s)==1) for i in (0,1)]
    rows=[]
    for h,s,a in layouts:
        lo,hi,sel=a[0],a[0] if len(s)==1 else None,a[1]
        calc=len(s)>1 and (lo<=row[0][0] or sel<=row[1][0])
        if calc:
            lo,hi,lb,more=prove(h,s,sel<=row[1][0])
            sel=max(sel,lb)
            if more is not None:
                partial=more
                assert sel<=partial[1]
        rows.append(dict(d=2*sum(s)-1,h=h,g=len(s),s=list(s),b=h*len(s),
                         full_lb=lo,full_ub=hi,q90_lb=sel,convolution=calc))
    opt=min(e["full_ub"] for e in rows if e["full_ub"] is not None)
    full=[e for e in rows if e["full_lb"]<=opt]
    kept=[e for e in rows if e["q90_lb"]<=row[1][0]]
    # Rotation by 180 degrees exchanges the two lists of widths and
    # adds the XOR of the message to the logical observable.
    assert [(e["h"],e["s"]) for e in full]==[(12,[3,4]),(12,[4,3])]
    assert [(e["h"],e["s"]) for e in kept]==[(22,[12])]
    assert sum(e["convolution"] for e in rows)==11
    pair=chain(23,23)
    def enclose(x):
        return [limit(x[0]),limit(x[1],True)]
    top=max(e["full_lb"] for e in full),opt
    assert 0<top[0]<=top[1]<pair[0] and pair[1]<partial[0]
    d13=[enclose(top),enclose(partial)]
    d23=[enclose((v,v)) for v in pair]
    for z in rows:
        for k in ("full_lb","full_ub","q90_lb"):
            z[k]=limit(z[k],k.endswith("_ub"))
    return dict(budget=24,rate=str(r),yield_order=["1","9/10"],
                candidates=rows,risks={"13":d13,"23":d23},
                winners=[dict(d=13,h=12,g=2,bits=24),dict(d=23,h=22,g=1,bits=22)])


def simulate(args):
    d,p,i,seed=args
    h,g=d-1,24//(d-1)
    assert h*g==24 and mc.T==25 and mc.BATCH==500
    c,grid,raw=mc.memory(d=d,rate=p/10000)
    order,idx,decoder=mc.projected(c,grid,raw,h,g,1)
    assert decoder.num_detectors==600 and grid.shape==(26,h,(d+1)//2)
    sampler=c.compile_detector_sampler(seed=seed)
    k=0
    digest=hashlib.sha256()
    for j in range(0,N,mc.BATCH):
        x,y=sampler.sample(mc.BATCH,separate_observables=True)
        digest.update(np.packbits(x,axis=1).tobytes())
        digest.update(np.packbits(y[:,0]).tobytes())
        a=np.bitwise_xor.reduceat(x[:,order],idx,axis=1,dtype=np.uint8)
        if not j:
            z=x[:,grid]
            t=z.copy() if d==7 else np.stack([np.bitwise_xor.reduce(z[:,:,:,:4],axis=3),np.bitwise_xor.reduce(z[:,:,:,4:],axis=3)],axis=3)
            t[:,-2]^=t[:,-1]
            assert np.array_equal(a,t[:,:-1].reshape(mc.BATCH,600))
        k+=int((decoder.decode_batch(np.ascontiguousarray(a))[:,0]!=y[:,0]).sum())
    result=dict(d=d,h=h,g=g,p=p,batch=i,k=k,n=N,seed=seed,raw_sha256=digest.hexdigest(),circuit_sha256=hashlib.sha256(str(c).encode()).hexdigest())
    return result


def aggregate(samples):
    assert [(z["d"],z["p"],z["batch"],z["seed"]) for z in samples]==PLAN
    assert len({z["seed"] for z in samples})==len(PLAN)
    assert len({z["raw_sha256"] for z in samples})==len(PLAN)
    for x in samples:
        assert x["n"]==N and x["h"]*x["g"]==24 and x["h"]+1==x["d"]
    rates=[]
    for p in (10,15,20):
        for d in (7,13):
            sel=[x for x in samples if (x["p"],x["d"])==(p,d)]
            assert len({x["circuit_sha256"] for x in sel})==1
            counts=mc.outcome(sum(x["k"] for x in sel),sum(x["n"] for x in sel))
            z=sel[0]
            rates.append(dict(noise=p/10000,d=d,h=z["h"],g=z["g"],**counts))
    assert sum(x["n"] for x in rates)==6_000_000
    assert all((a["risk"]>b["risk"])==(a["noise"]==.001)
               for a,b in zip(rates[::2],rates[1::2]))
    return dict(rounds=25,rank=600,seed_block=N,batch=mc.BATCH,p_unit=1e-4,
                simulations=samples,rates=rates)


def compute(resample):
    result=ideal()
    if resample:
        with ProcessPoolExecutor(max_workers=4) as pool:
            samples=list(pool.map(simulate,PLAN))
    else:
        samples=report()["circuit"]["simulations"]
    return dict(ideal=result,circuit=aggregate(samples))


def report():
    return json.loads(FILE.read_bytes())


def verified(resample=False):
    data=compute(resample)
    assert data==report(),"Finite design or seeded circuit results differ"
    return data


def typeset():
    z=report()
    ideal=z["ideal"]
    def same(low,high,fmt):
        a,b=[format(float(x),fmt) for x in (low,high)]
        assert a==b
        return a
    x,y=ideal["risks"]["13"],ideal["risks"]["23"]
    def ratio(a,b):
        return same(Q(a[0])/Q(b[1]),Q(a[1])/Q(b[0]),".2f")
    def sci(bounds):
        m,e=same(*bounds,".5e").split("e")
        return m+r"\times 10^{"+str(int(e))+"}"
    w,t=ideal["winners"]
    values=dict(linkBudget=ideal["budget"],linkCount=len(ideal["candidates"]),
                linkDP=sum(a["convolution"] for a in ideal["candidates"]),
                linkFull=w["d"],linkPart=t["d"],linkH=w["h"],linkG=w["g"],
                linkBits=t["bits"],linkAllRatio=ratio(y[0],x[0]),linkSelRatio=ratio(x[1],y[1]),
                linkAllA=sci(x[0]),linkAllB=sci(y[0]),linkSelA=sci(x[1]),linkSelB=sci(y[1]))
    rows=z["circuit"]["rates"]
    assert z["circuit"]["rounds"]==mc.T and z["circuit"]["rank"]==ideal["budget"]*mc.T
    assert rows[1]["d"]==w["d"] and rows[1]["g"]==w["g"]
    values["linkTau"]=f'{ideal["budget"]*float(Q(ideal["rate"])):.2f}'
    values["linkSmall"]=rows[0]["d"]
    values["linkQSmall"]=rows[0]["d"]**2
    values["linkQFull"]=w["d"]**2
    values["linkTotal"]=mc.number(sum(e["n"] for e in rows))
    values["linkLowFactor"]=f'{rows[0]["risk"]/rows[1]["risk"]:.2f}'
    values["linkHighFactor"]=f'{rows[-1]["risk"]/rows[-2]["risk"]:.2f}'
    table=[]
    for i,a in enumerate(rows):
        tag=["Low","Mid","High"][i//2]
        pct=f'{a["noise"]*100:.2f}'
        err=f'{100*a["risk"]:.4g}'
        values["link"+tag]=pct
        values["link"+tag+("A" if i%2==0 else "B")]=err
        lo,hi=a["interval"]
        table.append(" & ".join([pct,str(a["d"]),str(a["h"]),str(a["g"]),mc.number(a["n"]),
                         mc.number(a["fail"]),err,f"[{100*lo:.4g}, {100*hi:.4g}]"])+r"\\")
    return values,{"si_link_mc.tex":"\n".join(table)+"\n"}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to check the finite design.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Also repeat all circuit shots.")
    verified(parser.parse_args().check)
    print("Verified the patch controls and the circuit comparison in Table S4.")
