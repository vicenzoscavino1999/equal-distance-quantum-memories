"""A comparison for full logical word risk. Row selection uses only the circuit columns."""
from geometry import *
import json,math,time
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import beta
from functools import lru_cache
from pathlib import Path

D=1<<62
ROOT=Path(__file__).resolve().parent
P=[F(1,1000),F(1,500),F(1,2000)]
def load():
    assert B.digest((ROOT/'selection.json').read_bytes())=='49474e9b4a5541b090bee55fbe294b422a46359a2a1a9549aa0f0726d36838a0'
    s=json.loads((ROOT/'selection.json').read_bytes())
    return [s['maps'][str(i)]['candidate']['groups'] for i in s['primary']]
@lru_cache(None)
def cell(key,p):
    a,b,c=key
    x=(1-2*p)**(8*a)*(1-4*p/3)**(4*b)*(1-16*p/15)**c
    lo,hi=0,D//2
    while hi-lo>1:
        mid=(lo+hi)//2
        if (D-2*mid)**8*x.denominator>=D**8*x.numerator:lo=mid
        else:hi=mid
    assert F(D-2*lo,D)**8>=x>F(D-2*hi,D)**8
    return lo
@lru_cache(None)
def scene(j):
    p=P[j];c,d,H,L,K=model(float(1000*p));groups=load()
    rates=[cell(t,p) for t in K]
    assert max(abs(x/D-pi) for x,pi in zip(rates,d.probs,strict=True))<1e-13
    return d,H,L,K,groups,rates
def cut(cols,rates,subset,t):
    # Risk on W<=t, with outside coordinates revealed. All integer numerators.
    from math import prod
    z=prod(D-rates[i] for i in subset); denom=D**len(subset)
    words={0:z}
    for w in range(1,t+1):
        for ids in combinations(subset,w):
            mass=z//prod(D-rates[i] for i in ids)*prod(rates[i] for i in ids)
            v=0
            for i in ids:v^=cols[i]
            words[v]=words.get(v,0)+mass
    mx={}
    for v,m in words.items():mx[v>>12]=max(mx.get(v>>12,0),m)
    return F(sum(words.values())-sum(mx.values()),denom)
def bounds(j):
    d,H,L,K,groups,rates=scene(j)
    cols=signatures(H,L,groups[1]);cl=rivals(cols)
    idx=sorted(i for ids in cl.values() for i in ids)
    low=[cut(cols,rates,idx,w) for w in [1,2,3]]
    assert 0<low[0]<=low[1]<=low[2]<1
    return dict(p=str(P[j]),genie_coordinates=idx,n_classes=len(cl),floor_lower_1e12=[int(10**12*r) for r in low],
                numerator=str(low[-1].numerator),denominator=str(low[-1].denominator))
def cp(k,n):
    # Exact check at a conservative upper grid point for the one-sided interval.
    # At the mode, the weight is 1. Walk outwards with directed integers.
    denom=10**8
    a=1+math.ceil(denom*float(beta.isf(1/300,k+1,n-k)))
    m=((n+1)*a)//denom; assert k<m<n and 0<a<denom
    base=1<<120
    total=base;tail=0
    for sign in (1,-1):
        low=high=base;i=m
        while 0<=i+sign<=n:
            if sign==1:A,C=(n-i)*a,(i+1)*(denom-a)
            else:A,C=i*(denom-a),(n-i+1)*a
            assert A<=C
            low=low*A//C;high=(high*A+C-1)//C
            i+=sign; total+=low
            if i<=k:tail+=high
    assert tail*300<total
    return F(a,denom)
def batch(arg):
    j,i=arg
    d,H,L,K,groups,rates=scene(j)
    rng=np.random.Generator(np.random.PCG64(29010000+10*j+i))
    # 62 uniform bits per independent mechanism. No floating-point sampler.
    th=np.array(rates,np.uint64)
    U=rng.bit_generator.random_raw((4096,len(rates)))
    U>>=2
    row,col=np.nonzero(U<th)
    del U
    HL=np.vstack((H,L)).T
    shots=np.zeros((4096,300),np.uint8)
    np.bitwise_xor.at(shots,row,HL[col])
    assert np.array_equal(shots[:32],np.asarray([np.bitwise_xor.reduce(HL[col[row==s]],axis=0) for s in range(32)]))
    # One fixed receiver per trial. Verify invariance to decoding order on a prefix.
    stats=[];err=[]
    for g in groups:
        e,s,_=B.decode(d,g,shots)
        assert np.array_equal(e[:32],B.decode(d,g,shots[:32][::-1].copy())[0][::-1])
        stats.append(s);err.append(e)
    return j,i,dict(digest=B.digest(np.packbits(shots).tobytes()),receiver=stats,
        contingency=np.bincount(2*err[0].astype(int)+err[1].astype(int),minlength=4).tolist())
def collect(records):
    out=[]
    for j,p in enumerate(P):
        data=[r for a,i,r in records if a==j]
        assert len(data)==8
        table=np.sum([t['contingency'] for t in data],axis=0)
        n=int(table.sum());assert n==32768
        k=int(table[2]+table[3]);bad=int(table[1]+table[3])
        assert [k,bad]==[sum(x['receiver'][i]['word_errors'] for x in data) for i in range(2)]
        u=cp(k,n)+F(2304,D)
        v=bounds(j);l=F(v['floor_lower_1e12'][-1],10**12)
        s=dict(p=str(p),n=n,errors=[k,bad],contingency=table.tolist(),upper_good=str(u),
               upper_good_ceil_1e10=math.ceil(10**10*u),lower_bad=v,separated=u<l)
        print(str(p),n,k,bad,'upper',float(u),'lower',float(l),s['separated'],flush=True)
        out.append(s)
    return dict(results=out,batches=records)
def main(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[]
        for j,i,r in pool.map(batch,[(j,i) for j in range(3) for i in range(8)]):
            print(j,i,r['contingency'],flush=True)
            rows.append([j,i,r])
    return collect(rows)
