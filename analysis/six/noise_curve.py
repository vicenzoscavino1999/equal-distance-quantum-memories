"""Noise tolerance at 10% logical error, Figure 2. All x entries in grid.json
are millionths of (d+1)p. Stage 1 screens six group counts, stage 2 compares
the two finalists, stages 4/5/8 test P/M on the independent interpolation grid.
Stage 6 locates the percolation crossover and 7 tests it. The fresh checks use
stage 7 with repeat >=100 for erasures and stage 9 for M at the largest size.
The default run uses archived count data. Add --resample for seeded replay.
"""
from pathlib import Path
import argparse,json,math,hashlib,sys
from functools import lru_cache
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pymatching as pm, scipy.sparse as sp
from intermediate import sc,one_sided,M,L,R
from collections import Counter,defaultdict
from scipy.stats import beta
from last_reading import closure_counts,bias_sq,weighted

def spec(r):
    return tuple(r[k] for k in ('stage','d','g','x','rep','n'))

def get(phase):
    return [r for r in RECORDS if r['stage']==phase]

here=Path(__file__).resolve().parent
RECORDS=json.loads((here/'grid.json').read_bytes())
D=(25,49,73,97,121,145,169,193,241)
G=(2,3,4,6,8,12)
X0=(50000,65000,80000,89000,98000,104000,109000,114000,121000)
def height(d,g):return 2*((d-1)//(2*g))
@lru_cache(1)
def raw(d):return sc.geom(d,3)
def graph(d,g):
    h=height(d,g)
    # T=3 supplies the time-invariant bulk, initial and last events.
    k=h*g; end=k*(d-1); n=end+h
    def block(v):
        if v==L:return n
        if v==R:return n+1
        t,r,i=v
        return (t-1)*k+(r-1)*g+i if t!=3 else end+r-1
    folded=sc.fold(raw(d),d,g,h)
    # Define three cases, including the interface before the final reading.
    # Edges starting at t=2 are repeated d-3 times intact, then closed.
    A={};B=[]
    for (a,b),abc in folded.items():
        t=min(v[0] for v in (a,b) if v[0]>0)
        if t==2:
            def bulk(v):
                if v in (L,R):return block(v)
                return (v[0]-1)*k+(v[1]-1)*g+v[2]
            B.append((*sorted([bulk(a),bulk(b)]),*abc))
        def move(v):
            z=block(v)
            return z+(d-3)*k if t==2 and v[0]==2 else z
        u,v=sorted([move(a),move(b)])
        if u!=v:A[u,v]=tuple(x+y for x,y in zip(A.get((u,v),(0,0,0)),abc))
    head=np.array([(*key,*val) for key,val in A.items()],np.int32)
    mid=np.array(B,np.int32)
    block2=np.broadcast_to(mid,(d-3,*mid.shape)).copy()
    offsets=(np.arange(d-3,dtype=np.int32)*k)[:,None]
    block2[:,:,0]+=offsets
    block2[:,mid[:,1]<n,1]+=offsets
    ar=np.vstack([head,block2.reshape(-1,5)])
    ar=ar[np.lexsort((ar[:,1],ar[:,0]))]
    assert np.all(ar[:,0]<ar[:,1]) and ar[-1,0]==n-1 and ar[:,1].max()==n+1
    assert not np.any((np.diff(ar[:,0])==0)&(np.diff(ar[:,1])==0))
    return ar
@lru_cache(2)
def matrices(d,g):
    ar=graph(d,g)
    uv=ar[:,:2].copy()
    n=int(uv[:,1].max())-1
    assert np.array_equal(np.unique(uv),np.arange(n+2))
    check=sp.csc_matrix((np.ones(2*len(uv),np.uint8),uv.ravel(),np.arange(0,2*len(uv)+1,2,dtype=np.int32)),shape=(n+2,len(uv)))
    # Integer packing of a small number of edge types.
    assert ar[:,2:].min()>=0 and ar[:,2:].max()<2**20
    code=ar[:,2:]@np.array([1,2**20,2**40],np.int64)
    abc,loc,ix=np.unique(code,return_index=True,return_inverse=True)
    return uv,n,check[:n,:],check[n:n+1,:],ar[loc,2:],ix
def simulate(r):
    phase,d,g,x,rep,N=spec(r)
    uv,n,check,logical,abc,ix=matrices(d,g)
    p=F(x,10**6*(d+1))
    erase=(phase in (6,7))
    rate=np.array([one_sided(tuple(map(int,q)),p,not erase) for q in abc],np.int64)[ix]
    if not erase:
        pr=rate/float(M)
        m=pm.Matching.from_check_matrix(check,faults_matrix=logical,weights=np.log((1-pr)/pr),use_virtual_boundary_node=True,merge_strategy='disallow')
        assert m.num_fault_ids==1 and m.num_detectors==n and m.num_edges==len(uv)
    seed=[48012027,phase,d,g,x,rep]
    rng=np.random.Generator(np.random.PCG64(seed))
    bsz=max(4,min(512,2400000//len(uv)))
    obs=[]
    for i in range(0,N,bsz):
        z=min(bsz,N-i)
        j,e=np.nonzero(rng.random((z,len(uv)))<(rate/float(M)))
        ends=uv[e]+(j*(n+2))[:,None]
        total=z*(n+2)
        if erase:
            A=sp.csr_matrix((np.ones(len(e),np.uint8),ends.T),shape=(total,total))
            labs=sp.csgraph.connected_components(A,directed=False,return_labels=True)[1].reshape(z,n+2)
            obs.extend(labs[:,n]==labs[:,n+1])
        else:
            y=np.bincount(ends.ravel(),minlength=total).reshape(z,n+2).astype('u1')&1
            obs.extend(m.decode_batch(np.ascontiguousarray(y[:,:n]))[:,0]!=y[:,n])
    b=np.asarray(obs,np.uint8)
    out=dict(stage=phase,d=d,g=g,h=height(d,g),x=x,rep=rep,n=N,k=int(b.sum()),edges=len(uv),seed=seed,sha256=hashlib.sha256(b.tobytes()).hexdigest())
    assert out==r,(r,out)
    return N

def first():
    return [(1,d,g,x,0,384 if d<=97 else 224 if d<=145 else 128) for d,x in reversed(list(zip(D,X0))) for g in G]
def split(phase,d,g,x,n,step):
    return [(phase,d,g,x,i//step,min(step,n-i)) for i in range(0,n,step)]
def finalist(d):
    rows=[t for t in get(1) if t['d']==d]
    assert len(rows)==len(G)
    return [r['g'] for r in sorted(rows,key=lambda t:(t['k'],t['g']))[:2]]
def refine():
    return [(2,d,g,x,0,n) for d,x,n in zip(D,X0,(1600,1200,900,800,640,480,464,432,400)) for g in finalist(d)]
def winner(d):
    rows=[t for t in get(2) if t['d']==d]
    assert len(rows)==2
    return min(rows,key=lambda t:(t['k'],t['g']))['g']
def evaluate_p():
    tasks=[]
    for d,center,side,n in zip(D,[43000]+[44000]*8,[4100,3300,2750,2450,2180,2050,1920,1800,1630],[5200,3600,2600,2150,1700,1450,1120,880,656]):
        for x in (center-side,center,center+side):
            tasks+=split(4,d,1,x,n,1600 if d<=97 else 440 if d<=145 else 128 if d<241 else 64)
    return tasks
def evaluate_m():
    tasks=[]
    for d,center,side,n in zip(D,X0,[6800,7900,9300,10000,11000,12200,12700,13200,14100],[5200,4000,3200,2800,2400,2050,1800,1600,1520]):
        g=winner(d)
        for x in (center-side,center,center+side):
            tasks+=split(5,d,g,x,n,1200 if d<=97 else 480 if d<=145 else 240)
    return tasks
def erase_pilot():
    return [(6,d,1,x,0,144) for d in D for x in (64000,68000,72000,76000)]
def init():
    tasks=refine()[::-1]+erase_pilot()+evaluate_p()
    tasks.sort(key=lambda z:(z[0]!=2,z[0]!=6,-z[1],z[4]))
    return tasks
def probes():
    tasks=[]
    for d,xm,xp,n in zip(D,[46700,60900,71000,80700,89800,95000,100000,105500,113000],
                            [71200,71000,70500,70200,70200,70200,70200,70200,70200],
                            [4200,4000,4000,3600,3400,3200,3000,3000,3400]):
        tasks+=split(7,d,1,xp,3000,500)
        tasks+=split(8,d,winner(d),xm,n,500 if d>=97 else 1000)
    return tasks
def validation():
    return [(7,241,1,70200,100+i,500) for i in range(6)]+[(9,241,6,119400,i,256) for i in range(40)]
def tail(n,k,q,up=False):
    """Exact inclusive binomial probability. Integer division at each step."""
    if up:return tail(n,n-k,1-q)
    a,b=q.numerator,q.denominator-q.numerator
    mass=total=1
    for j in range(1,k+1):
        mass,rem=divmod(mass*(n+1-j)*a,j)
        assert not rem
        total=total*b+mass
    return F(total*b**(n-k),(a+b)**n)
def cutoff(k,n,side,den,scale=1000000):
    # Propose a rounded endpoint, then check its direction exactly.
    if side=='lower':return scale-cutoff(n-k,n,'upper',den,scale)
    if k==n:return scale
    z=math.ceil(scale*beta.isf(1/den,k+1,n-k))
    assert tail(n,k,F(z,scale))<=F(1,den)
    return z
def cross(obs,t=.1):
    """First intersection with the 10% line in the piecewise linear grid."""
    assert obs[0][1]<t<obs[-1][1],obs
    for (x0,y0),(x1,y1) in zip(obs,obs[1:]):
        if y1>=t:return (x0+(t-y0)/(y1-y0)*(x1-x0))*1e-6
    raise AssertionError
def profile(obs):
    curves=[[],[],[]]
    for x,k,n in obs:
        for seq,v in zip(curves,(k/n,cutoff(k,n,'upper',2520)/1e6,cutoff(k,n,'lower',2520)/1e6)):
            seq.append((x,v))
    a,b,c=map(cross,curves)
    assert b<=a<=c
    return (a,b,c)
def order(d):
    # A deterministic bound for all encoders with the prescribed final word.
    lo,hi=0,4000
    while hi-lo>1:
        j=(lo+hi)//2
        sq=[bias_sq(F(j,10000*(d+1)),r) for r in closure_counts(d)]
        if weighted(d,sq,10**18)[0]>F(1,10):hi=j
        else:lo=j
    return hi/10000
def collect():
    specs=first()+init()+evaluate_m()+probes()+validation()
    required=set(specs)
    rows=RECORDS
    assert len(required)==len(specs)==len(rows)
    assert len({tuple(r['seed']) for r in rows})==len(rows)
    for r in rows:
        u=tuple(r[i] for i in ('stage','d','g','x','rep','n'))
        required.remove(u)
        assert r['seed']==[48012027,*u[:5]]
        assert len(r['sha256'])==64 and 0<=r['k']<=r['n']
    assert not required
    groups=defaultdict(lambda:[0,0])
    for r in rows:
        phase,d,g,x,rep,n=[r[t] for t in ('stage','d','g','x','rep','n')]
        if phase in (1,2,6):continue
        name={4:'P',5:'M',7:'E',8:'M',9:'holdM'}[phase]
        if phase==7 and rep>=100:name='holdE'
        z=groups[d,name,x]
        z[0]+=r['k'];z[1]+=n
        assert (d-1)==g*r['h']
    totals=Counter()
    for r in rows:totals[str(r['stage'])]+=r['n']
    assert len(groups)==74
    print('Total',sum(totals.values()),totals)
    return groups,totals
def analyze():
    data,totals=collect()
    cells=[]
    for (d,name,x),(k,n) in sorted(data.items()):
        er=name in ('E','holdE')
        prob=tail(n,k,F(9,25) if er else F(1,10),er)
        ok=prob<=F(1,74000)
        cells.append(dict(d=d,role=name,g=winner(d) if name.endswith('M') else 1,x=x,n=n,k=k,
                          prob=float(prob),qualifies=ok))
    a=[]
    def grid(d,name):return [(r['x'],r['k'],r['n']) for r in cells if r['d']==d and r['role']==name]
    def certified(d,name):return [r['x'] for r in cells if r['d']==d and r['role']==name and r['qualifies']]
    for d in D:
        p=profile(grid(d,'P'));m=profile(grid(d,'M'))
        ratio=m[0]/p[0],m[1]/p[2],m[2]/p[1]
        p_lo=max(certified(d,'P'))
        p_hi=min(certified(d,'E'))
        m_grid=max(certified(d,'M'))
        m_lo=m_grid
        floor=F(m_lo,p_hi)
        if d==241 and certified(d,'holdM') and certified(d,'holdE'):
            m_lo=max(m_lo,certified(d,'holdM')[0])
            floor=max(floor,F(certified(d,'holdM')[0],certified(d,'holdE')[0]))
        m_hi=order(d)
        row=dict(d=d,g=winner(d),layers=(d-1)//winner(d),p=p,m=m,gain=ratio,
                 p_opt_lo=p_lo/1e6,p_opt_hi=p_hi/1e6,m_opt_lo=m_lo/1e6,
                 m_opt_hi=m_hi,gain_grid=str(F(m_grid,p_hi)),gain_opt_min=str(floor))
        a.append(row)
        print(d,winner(d),*(f'{q:.5f}' for q in p+m),*(f'{q:.3f}' for q in ratio),
              p_lo,p_hi,m_grid,m_lo,m_hi,f'{float(floor):.4f}')
    out=dict(trials=totals,counts=cells,results=a)
    for z in cells:
        if z['role'].startswith('hold'):
            k,n=z['k'],z['n']
            z['endpoint']=cutoff(k,n,'upper' if z['role']=='holdM' else 'lower',74000)
            print(z)
    return out

def recheck():
    from switch import closed
    for d,g in ((25,1),(25,6),(49,4)):
        projected=closed(d,g)
        mat=np.array([(*k,*v) for k,v in sorted(projected.items())])
        mat[:,:2]=np.unique(mat[:,:2],return_inverse=True)[1].reshape(-1,2)
        assert np.array_equal(mat,graph(d,g))
    for d,g in ((7,1),(13,3),(25,8)):
        sc.dem_check(d,d,.044/(d+1))
        folded=sc.fold(sc.geom(d,d),d,g,height(d,g))
        h=height(d,g)
        n=(d-1)*g*h+h
        def c(v):
            if v==L:return n
            if v==R:return n+1
            t,j,i=v
            return (t-1)*g*h+(j-1)*g+i if t<d else (d-1)*g*h+j-1
        direct=defaultdict(lambda:np.zeros(3,np.int64))
        for (u,v),abc in folded.items():
            a,b=sorted([c(u),c(v)])
            if a!=b:direct[a,b]+=np.array(abc)
        assert np.array_equal(np.array([(*k,*v) for k,v in sorted(direct.items())]),graph(d,g))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resample',action='store_true')
    parser.add_argument('--workers',type=int,default=6)
    opts=parser.parse_args()
    if not __debug__:raise ValueError('Omit -O to enable the checks.')
    if opts.resample:
        records=sorted(RECORDS,key=lambda r:(-r['d'],r['g'],r['stage'],r['rep']))
        n=0
        with ProcessPoolExecutor(max_workers=opts.workers) as pool:
            for i,m in enumerate(pool.map(simulate,records),1):
                n+=m
                if i%25==0:print('Replayed',i,len(records),flush=True)
        assert n==237042
        print('Replayed all',n,'draws.',flush=True)
    recheck()
    out=analyze()
    stored=json.loads((here/'tolerance.json').read_bytes())
    assert out['trials']==stored['trials'] and out['counts']==stored['counts']
    assert json.loads(json.dumps(out['results']))==stored['results']
    q={z['role']:z for z in out['counts'] if z['role'].startswith('hold')}
    assert q['holdE']['endpoint']==504880 and q['holdM']['endpoint']==90534
    assert (1-2*F(1481,10000))**2>1-F(504880,1000000)
    assert F(out['results'][-1]['gain_opt_min'])==F(199,117)>F(17,10)
    assert all((F(x['gain_opt_min'])>1)==(x['d']>=73) for x in out['results'])

if __name__=='__main__':main()
