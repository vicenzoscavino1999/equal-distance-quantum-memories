"""Upper confidence limits for the 24-group strip at x=0.312. Python 3.12."""
import os
import sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from functools import cache
from hashlib import sha256
import math, time, json, argparse
import numpy as np
import scipy.sparse as sp
from scipy.stats import beta
import pymatching as pm
import stim
from collections import Counter

X=F(312,1000)
M=2**32
G=24

def template(d,T=3):
    assert (d-1)%48==0 and T>=3
    h=(d-1)//G
    n=(d+1)//2
    raw=defaultdict(lambda:[0,0,0])
    def vertex(t,i,k):
        if i==0:return -2
        if i>h:return -1
        return t*(d-1)+(i-1)*G+(k*G//n)
    def inc(m,n,a,b,c):
        if m==n or not (a+b+c):return
        x=raw[min(m,n),max(m,n)]
        x[0]+=a;x[1]+=b;x[2]+=c
    for t in range(T):
        s=min(T-1,t+1)
        for i in range(1,h+2):
            for l in range(1,d+1):
                k=(l-i%2)//2
                z=(l-(i-1)%2)//2
                u=vertex(t,i-1,z);v=vertex(t,i,k)
                u1=vertex(s,i-1,z);v1=vertex(s,i,k)
                o=(l+i)%2
                inc(u,v,int(t in (0,T-1)),2,4+12*o*(l>1))
                inc(u1,v1,0,0,4+12*o*(l<d))
                inc(v,u1,0,0,(1-o)*(8*(i>1)+4*(l>1)+4*(l<d)))
                inc(u,v1,0,0,8*o*(i>1))
        for i in range(1,h+1):
            for k in range(n):
                u=vertex(t,i,k)
                inc(u,vertex(s,i,k),2,0,8*(1+(0<2*k+i%2<d)))
                if k:inc(u,vertex(s,i,k-1),0,0,8)
    return {edge:tuple(c) for edge,c in raw.items()}

@cache
def upper(abc,p):
    a,b,c=abc
    f=(1-2*p)**(8*a)*(1-4*p/3)**(4*b)*(1-16*p/15)**c
    num=f.numerator*M**8
    lo,hi=0,M//2
    while hi-lo>1:
        k=(lo+hi)//2
        if (M-2*k)**8*f.denominator>=num:lo=k
        else:hi=k
    assert (M-2*hi)**8*f.denominator<num<=(M-2*lo)**8*f.denominator
    return hi

def graph(d):
    # Unroll three local time types. Both negative terminals stay fixed.
    src=template(d)
    sets=[[],[],[]]
    for (u,v),abc in sorted(src.items()):
        t=(u if u>=0 else v)//(d-1)
        sets[t].append((u,v,upper(abc,X/(d+1))))
    blocks=[]
    for base, shifts in zip(sets,([0],range(d-2),[d-3])):
        init=np.array(base,dtype=np.int64)
        arr=np.tile(init,(len(shifts),1))
        ofs=(d-1)*np.repeat(np.array(shifts,dtype=np.int32),len(base))
        arr[:,1]+=ofs
        arr[:,0]+=ofs*(arr[:,0]>=0)
        blocks.append(arr)
    c=np.vstack(blocks)
    u,v,m=c.T
    assert min(v)>=0 and max(v)<d*(d-1) and np.all(u<v)
    assert np.all((m>0)&(m<M//2))
    return u.astype(np.int32),v.astype(np.int32),m.astype(np.uint32)

def decoder(n,u,v,m):
    ind=np.column_stack((u,v)).ravel()
    ind=ind[ind>=0]
    ptr=np.r_[0,np.cumsum(1+(u>=0))].astype(np.int32)
    H=sp.csc_matrix((np.ones(len(ind),dtype=np.uint8),ind,ptr),shape=(n,len(u)))
    F0=sp.csc_matrix((u==-2)[None,:].astype(np.uint8))
    weights=np.log((float(M)-m)/m)
    matcher=pm.Matching.from_check_matrix(H,weights=weights,faults_matrix=F0,
                            merge_strategy='disallow',use_virtual_boundary_node=True)
    assert matcher.num_edges==len(u) and matcher.num_detectors==n and matcher.num_fault_ids==1
    return matcher

def run(d,N,seed):
    t0=time.perf_counter()
    n=d*(d-1)
    u,v,m=graph(d)
    digest=sha256(u.tobytes()+v.tobytes()+m.tobytes()).hexdigest()
    H=decoder(n,u,v,m)
    print('Built',d,len(u),'edges in',round(time.perf_counter()-t0,2),'s',flush=True)
    U=np.where(u>=0,u,n+2+u).astype(np.int32)
    assert np.array_equal(U==n,u==-2) and np.array_equal(U==n+1,u==-1)
    rng=np.random.Generator(np.random.PCG64(seed))
    b=min(64,max(1,8000000//len(u)))
    fail=[]
    for start in range(0,N,b):
        count=min(b,N-start)
        z,i=np.nonzero(rng.integers(0,M,size=(count,len(u)),dtype=np.uint32)<m)
        offset=z.astype(np.int32)*(n+2)
        syn=(np.bincount(offset+U[i],minlength=count*(n+2))+
             np.bincount(offset+v[i],minlength=count*(n+2))).reshape(count,n+2).astype(np.uint8)&1
        fail.append(H.decode_batch(np.ascontiguousarray(syn[:,:n]))[:,0]!=syn[:,n])
    flags=np.concatenate(fail).astype(np.uint8)
    elapsed=round(time.perf_counter()-t0,3)
    ret=dict(d=d,n=N,seed=seed,k=int(flags.sum()),edges=len(u),graph=digest,
             failures=sha256(flags.tobytes()).hexdigest())
    print('finished',d,N,seed,ret['k'],elapsed,flush=True)
    return ret


# These sizes, draw counts, seeds and error budget are fixed before sampling.
COUNTS={337:512,481:768,577:1024,625:1536,673:2048,721:2048,769:1536}
BUDGET=1000*len(COUNTS)
UNIT=10**6

def assignments():
    for d in reversed(COUNTS):
        for part in range((COUNTS[d]+511)//512):
            yield d,min(512,COUNTS[d]-part*512),80310000+100*d+part

def cp(k,n):
    if k==n:return UNIT
    # Beta quantile proposes an endpoint. Integer tail controls the direction.
    def beyond(t):
        rem=UNIT-t
        v=rem**n
        tail=v
        for i in range(k):
            v,r=divmod(v*(n-i)*t,(i+1)*rem)
            assert not r
            tail+=v
        return BUDGET*tail<=UNIT**n
    z=math.ceil(UNIT*beta.isf(1/BUDGET,k+1,n-k))
    assert 0<z<UNIT and beyond(z) and not beyond(z-1)
    return z

def summary(data):
    assert [(a['d'],a['n'],a['seed']) for a in data]==list(assignments())
    assert len({a['seed'] for a in data})==len(data)
    results=[]
    for d,n in COUNTS.items():
        group=[a for a in data if a['d']==d]
        assert len({a['graph'] for a in group})==1 and sum(a['n'] for a in group)==n
        k=sum(a['k'] for a in group)
        bound=cp(k,n)
        results.append(dict(d=d,n=n,k=k,upper_per_million=bound))
        print(d,n,k,bound,flush=True)
    return results

def rows(d,T,g,h):
    """Build the full signatures from the Clifford instructions and measurement record."""
    c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=T,after_reset_flip_probability=.002, before_measure_flip_probability=.002,after_clifford_depolarization=.002,before_round_data_depolarization=.002).flattened()
    masks=[0]*c.num_measurements
    count=0; seq=[]; C=Counter()
    for op in c:
        name=op.name
        if name in ('QUBIT_COORDS','TICK','SHIFT_COORDS'): continue
        q=[x.value for x in op.targets_copy()]
        if name in ('M','MR'): count+=len(q)
        if name in ('DETECTOR','OBSERVABLE_INCLUDE'):
            if name=='DETECTOR':
                x,y,t=map(int,op.gate_args_copy())
                if (x+y)%4 or y>2*h:continue
                # Numbering via check centres, final parity bit after h*g*T detectors.
                msg=min(T-1,t)*h*g+(y//2-1)*g+((x//4)*g//((d+1)//2))
            else:
                assert op.gate_args_copy()==[0]
                msg=h*g*T
            for i in q:
                assert 0<=count+i<count
                masks[count+i]^=1<<msg
        else:
            seq.append((name,q))
    assert count==len(masks)
    # Propagate masks of effects backward, with the circuit's measurement convention.
    x=[0]*c.num_qubits;z=x.copy()
    for name,v in reversed(seq):
        if name in ('M','MR'):
            count-=len(v)
            for j,u in enumerate(v):
                if name=='M': assert x[u]==z[u]==0
                x[u]=masks[count+j]; z[u]=0
        elif name=='R':
            for u in v:x[u]=z[u]=0
        elif name=='H':
            for u in v:x[u],z[u]=z[u],x[u]
        elif name=='CX':
            for i in reversed(range(0,len(v),2)):
                u,w=v[i:i+2]
                x[u]^=x[w];z[w]^=z[u]
        elif name=='X_ERROR':
            C.update((0,x[u]) for u in v)
        elif name=='DEPOLARIZE1':
            for u in v:
                C.update((1,i) for i in (x[u],z[u],x[u]^z[u]))
        elif name=='DEPOLARIZE2':
            for i in range(0,len(v),2):
                u,w=v[i:i+2]
                r=(x[u],z[u],x[u]^z[u]);s=(x[w],z[w],x[w]^z[w])
                C.update((2,i) for i in r+s)
                C.update((2,i^j) for i in r for j in s)
        else: raise ValueError(name)
    assert count==0
    edge={}
    for (k,m),v in C.items():
        if m==0:continue
        tag=m>>(T*g*h); m^=tag<<(T*g*h)
        ids=[]
        while m:
            f=m&-m; ids.append(f.bit_length()-1);m^=f
        assert len(ids)==1 or len(ids)==2 and not tag
        if len(ids)==1: ids.insert(0,-2 if tag else -1)
        edge.setdefault(tuple(ids),[0,0,0])[k]+=v
    return {e:tuple(ss) for e,ss in edge.items()}


def small_checks():
    for d,t in [(49,5),(97,3),(145,3)]:
        assert template(d,t)==rows(d,t,G,(d-1)//G)
    for d in (49,97,145):
        u,v,m=graph(d)
        assert {(int(i),int(j)):k for i,j,k in zip(u,v,m)}=={
            key:upper(c,X/(d+1)) for key,c in template(d,d).items()}
        n=(d-1)*d
        model=decoder(n,u,v,m)
        for i,j in zip(u,v):
            if i==-2:assert model.get_boundary_edge_data(j)['fault_ids']=={0}
            elif i==-1:assert not model.get_boundary_edge_data(j)['fault_ids']
            else:assert not model.get_edge_data(i,j)['fault_ids']
    print("Gate propagation, time expansion and logical marks agree.",flush=True)

def repeat(task):
    return run(*task)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    from concurrent.futures import ProcessPoolExecutor
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Repeat all 19 batches.')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    archived=json.loads(Path(__file__).with_name('samples.json').read_bytes())
    assert archived['tail_denominator']==BUDGET and F(archived['noise_scale'])==X
    assert summary(archived['batches'])==archived['results']
    small_checks()
    if args.replay:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row, reference in zip(pool.map(repeat, assignments()),archived['batches'],strict=True):
                assert row==reference, (row,reference)
        print('All 19 sampled graphs and failure vectors agree with the archive.')
