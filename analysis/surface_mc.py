"""Paired surface simulations for the layout controls in Table S3.

The reference archive contains binary failure flags in shot order. Run with
--check to sample fresh records at the reference seeds and compare every flag.
"""
import argparse
from collections import Counter, defaultdict, deque
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import hashlib
import json
from math import expm1, log, log1p
from pathlib import Path

import numpy as np
import pymatching as pm
from scipy.stats import beta
import stim

from surface import intervals

HERE = Path(__file__).resolve().parent
FLAGS = HERE / 'surface_mc.npz'
REPORT = HERE / 'surface_mc.json'
BATCH = 500
D = T = 25
P = .002
SCOUT = [(24,1), (6,4), (8,3), (12,2), (4,6), (24,2), (12,4), (8,6), (6,8), (24,13)]
TEST = [(24,1), (8,3), (24,2), (12,4)]
SAMPLES = {
    'explore': (20000, 20261226, [(h,g,0) for h,g in SCOUT]),
    'test': (50000, 90542026, [(h,g,f) for f in (1,0) for h,g in TEST])
}
IDEAL_N = 100000
IDEAL_SEEDS = {321: 272149, 1001: 272829}


def outcome(k,n):
    """Two-sided equal-tail 95% Clopper-Pearson limits, in probability units."""
    return dict(fail=k, n=n, risk=k/n,
                interval=[float(beta.ppf(.025,k,n+1-k)) if k else 0.,
                          float(beta.ppf(.975,k+1,n-k)) if k<n else 1.])


def pair(left,right):
    counts=np.bincount(2*left.astype(int)+right,minlength=4)
    return dict(zip(('neither','right_only','left_only','both'),map(int,counts)))


def ideal_flags(d,seed):
    """Independent edge-bundle XORs. Keep the same physical shots for both rules."""
    h=24
    n=(d+1)//2
    g,s=divmod(d-1,h)
    groups=[]
    rank=0
    for layer in range(h):
        split=layer<s
        groups.append([rank+j*g//n+int(split and j>0) for j in range(n)])
        rank+=g+int(split)
    assert rank==d-1
    # Bundle order is first occurrence in a row-major scan of data sites.
    edges=Counter()
    for row in range(h+1):
        for x in range(d):
            i=-1 if row==0 else groups[row-1][(x+(row-1)%2)//2]
            j=-2 if row==h else groups[row][(x+row%2)//2]
            edges[row,i,j]+=1
    base=[(j*n+g-1)//g for j in range(1,g)]
    graph=intervals(d,[([1] if i<s else [])+base for i in range(h)])
    assert sum(map(len,graph.values()))==2*len(edges)
    assert all(graph[i][j]==v for (_,i,j),v in edges.items())
    eta=Fraction(99,100)
    probs=np.array([float((1-eta**v)/2) for v in edges.values()])
    decoder=pm.Matching()
    for (_,i,j),p in zip(edges,probs,strict=True):
        w=log((1-p)/p)
        if i<0 or j<0:
            decoder.add_boundary_edge(max(i,j),weight=w,fault_ids={0} if i<0 else set())
        else:
            decoder.add_edge(i,j,weight=w)
    assert decoder.num_detectors==rank
    rng=np.random.default_rng(seed)
    u,i,j=np.array(list(edges)).T
    whole=float((1-eta**d)/2)
    out=np.empty((IDEAL_N,2),dtype=bool)
    for start in range(0,IDEAL_N,BATCH):
        syn=np.zeros((BATCH,rank+2),np.uint8)
        rows=np.zeros((BATCH,h+1),np.uint8)
        a,v=np.nonzero(rng.random((BATCH,len(edges)))<probs)
        for col in (i,j):
            np.bitwise_xor.at(syn,(a,col[v]),1)
        np.bitwise_xor.at(rows,(a,u[v]),1)
        assert np.array_equal(syn[:,-1],rows[:,0])
        # Omitted rows affect the majority decision but never the block message.
        extra=rng.binomial(d-h-1,whole,BATCH)
        out[start:start+BATCH,0]=rows.sum(axis=1)+extra>d//2
        out[start:start+BATCH,1]=decoder.decode_batch(np.ascontiguousarray(syn[:,:-2]))[:,0]!=syn[:,-1]
    return out


def memory(d=D, rounds=T, rate=P):
    c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=rounds,
        after_clifford_depolarization=rate, after_reset_flip_probability=rate,
        before_measure_flip_probability=rate, before_round_data_depolarization=rate)
    coords=c.get_detector_coordinates()
    grid=np.full((rounds+1,d-1,(d+1)//2),-1,dtype=int)
    for idx,loc in coords.items():
        x,y,t=map(int,loc)
        if (x+y)%4==0:
            assert 2<=y<=2*(d-1) and grid[t,y//2-1,x//4]==-1
            grid[t,y//2-1,x//4]=idx
    assert grid.min()>=0 and c.num_observables==1
    selected=set(grid.ravel())
    raw=[]
    for op in c.detector_error_model(decompose_errors=False).flattened():
        if op.type!='error':
            continue
        targets=op.targets_copy()
        rows=tuple(t.val for t in targets if t.is_relative_detector_id() and t.val in selected)
        mark=sum(t.is_logical_observable_id() for t in targets)
        assert len(rows)+mark<=2 and (not mark or rows)
        if rows:
            raw.append((rows,mark,log1p(-2*op.args_copy()[0])))
    return c,grid,raw


def projected(c,grid,raw,h,g,fold,*,interleaved=False):
    """Group each retained layer by interval or by position modulo g."""
    rounds=grid.shape[0]-1
    size=h*g*(rounds+1-fold)
    positions=grid[:,:h,:].ravel()
    j=np.arange(grid.shape[-1])
    groups=j%g if interleaved else j*g//len(j)
    times=np.minimum(np.arange(rounds+1),rounds-fold)
    index=((times[:,None]*h+np.arange(h))*g).ravel()
    img=(index[:,None]+groups).ravel()
    assert np.array_equal(np.unique(img),np.arange(size))
    image=np.full(c.num_detectors,-1,dtype=int)
    image[positions]=img
    order=positions[np.argsort(img,kind='stable')]
    starts=np.r_[0,np.cumsum(np.bincount(img))[:-1]]
    assert order.size==len(set(order)) and len(starts)==size
    # Combine equal projected columns by XOR before assigning log-odds weights.
    mass=defaultdict(float)
    for dets,mark,lp in raw:
        u,v=[int(image[j]) for j in dets]+[-1]*(2-len(dets))
        if u==v:
            assert mark==0
        else:
            mass[min(u,v),max(u,v),mark]+=lp
    m=pm.Matching()
    seen=set()
    adj=defaultdict(list)
    for (i,j,b),lp in sorted(mass.items()):
        assert (i,j) not in seen and (not b or i<0)
        seen.add((i,j))
        pe=-expm1(lp)*.5
        assert 0<pe<.5
        wt=log((1-pe)/pe)
        if i<0:
            m.add_boundary_edge(j,fault_ids={0} if b else set(),weight=wt)
            i=-(b+1)
        else:
            m.add_edge(i,j,weight=wt)
        adj[i].append(j)
        adj[j].append(i)
    assert m.num_detectors==size and m.num_fault_ids==1
    # Connectivity to a free boundary gives full rank. A shortest path
    # between the two free boundaries attains the projected distance.
    dist={-2:0}
    queue=deque([-2])
    while queue:
        u=queue.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v]=dist[u]+1
                queue.append(v)
    assert len(dist)==size+2 and dist[-1]==h+1
    return order,starts,m


def circuit_flags(c,grid,raw,label):
    shots,seed,designs=SAMPLES[label]
    models=[projected(c,grid,raw,*q) for q in designs]
    sampler=c.compile_detector_sampler(seed=seed)
    err=np.empty((shots,len(designs)),dtype=bool)
    digest=hashlib.sha256()
    for k in range(0,shots,BATCH):
        det,obs=sampler.sample(BATCH,separate_observables=True)
        digest.update(np.packbits(det,axis=1).tobytes())
        digest.update(np.packbits(obs[:,0]).tobytes())
        for i,(positions,starts,m) in enumerate(models):
            yy=np.bitwise_xor.reduceat(det[:,positions],starts,axis=1,dtype=np.uint8)
            if k==0:
                h,g,fold=designs[i]
                alt=det[0,grid[:,:h,:]]
                groups=np.arange(13)*g//13
                expected=np.stack([alt[:,:,groups==j].sum(2)%2 for j in range(g)],axis=2)
                if fold:
                    expected[-2]^=expected[-1]
                    expected=expected[:-1]
                assert np.array_equal(yy[0].reshape(T+1-fold,h,g),expected)
            pred=m.decode_batch(np.ascontiguousarray(yy))
            err[k:k+BATCH,i]=pred[:,0]!=obs[:,0]
    return err,digest.hexdigest()


def sample():
    flags={}
    hashes={}
    for d,seed in IDEAL_SEEDS.items():
        flags['ideal'+str(d)]=ideal_flags(d,seed)
    c,grid,raw=memory()
    hashes['circuit']=hashlib.sha256(str(c).encode()).hexdigest()
    for label in SAMPLES:
        print('Surface memory sample:',label,flush=True)
        flags[label],hashes[label]=circuit_flags(c,grid,raw,label)
    return flags,hashes


def summarize(flags,hashes):
    out=dict(d=D,rounds=T,rate=P,batch=BATCH,sha256=hashes,ideal={})
    for d,seed in IDEAL_SEEDS.items():
        a=flags['ideal'+str(d)]
        assert a.dtype==bool and a.shape==(IDEAL_N,2)
        out['ideal'][str(d)]=dict(seed=seed,row=outcome(int(a[:,0].sum()),IDEAL_N),
            block=outcome(int(a[:,1].sum()),IDEAL_N),paired=pair(*a.T))
    for name,(n,seed,designs) in SAMPLES.items():
        a=flags[name]
        assert a.dtype==bool and a.shape==(n,len(designs))
        rows=[]
        for i,(h,g,fold) in enumerate(designs):
            rows.append(dict(h=h,g=g,slices=T+1-fold,width=h*g,rank=h*g*(T+1-fold),
                distance=h+1,**outcome(int(a[:,i].sum()),n)))
        out[name]=dict(seed=seed,n=n,rows=rows)
        if name=='test':
            out[name]['comparisons']=[]
            for i in range(0,len(rows),2):
                l,r=rows[i:i+2]
                assert l['rank']==r['rank']
                cells=pair(a[:,i],a[:,i+1])
                assert l['fail']-r['fail']==cells['left_only']-cells['right_only']
                out[name]['comparisons'].append(dict(rank=l['rank'],**cells))
    return out


def report():
    return json.loads(REPORT.read_bytes())


def verified(resample=False):
    expected=report()
    with np.load(FLAGS,allow_pickle=False) as arrays:
        flags={k:arrays[k] for k in arrays.files}
    digests=expected['sha256']
    if resample:
        trial,digests=sample()
        assert set(trial)==set(flags)
        for key,mask in trial.items():
            assert np.array_equal(mask,flags[key]),'Seeded surface data differ: '+key
    current=summarize(flags,digests)
    assert current==expected,'Surface sample counts, intervals or hashes differ'
    return current


def number(n):
    return f'{n:,}'.replace(',','{,}')


def percent(k,n,places=2):
    return f'{(Decimal(100*k)/n).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP):.{places}f}'


def risk(row,k=2):
    return percent(row['fail'],row['n'],k)


def ci_text(row,k):
    a,b=row['interval']
    return f'[{100*a:.{k}f}, {100*b:.{k}f}]'


def typeset():
    z=report()
    i,j=[z['ideal'][str(d)]['block'] for d in IDEAL_SEEDS]
    a,b,c,d,*extra=z['test']['rows']
    small,large=z['test']['comparisons'][:2]
    values=dict(mcD=z['d'],mcRounds=z['rounds'],mcRate=f"{100*z['rate']:.1f}",
        mcScreen=number(z['explore']['n']),mcTest=number(a['n']),mcIdeal=number(i['n']),
        mcRowWidth=a['width'],mcDouble=c['width'],mcRowRank=number(a['rank']),mcDoubleRank=number(c['rank']),
        mcLayers=b['h'],mcGroups=b['g'],mcMoreLayers=d['h'],mcMoreGroups=d['g'],
        mcRowDistance=a['distance'],mcBlockDistance=b['distance'],mcMoreDistance=d['distance'],
        mcRow=risk(a),mcBlock=risk(b),mcLong=risk(c),mcMore=risk(d),
        mcDelta=percent(a['fail']-b['fail'],a['n']),mcSlices=extra[0]['slices'],
        mcRawRow=risk(extra[0]),mcRawBlock=risk(extra[1]),mcRawRank=number(extra[0]['rank']),
        mcRowOnly=number(small['left_only']),mcBlockOnly=number(small['right_only']),
        mcLongOnly=number(large['left_only']),mcMoreOnly=number(large['right_only']),
        mcSmall=risk(i,3),mcLarge=risk(j,3),mcSmallK=i['fail'],mcLargeK=j['fail'],
        mcRowK=number(a['fail']),mcBlockK=number(b['fail']),mcBatch=z['batch'],
        mcStart=z['explore']['seed'],mcSeed=z['test']['seed'])
    ideal=[]
    for dist,cell in z['ideal'].items():
        r=cell['block']
        ideal.append(' & '.join([number(int(dist)),str(cell['seed']),number(r['n']),str(r['fail']),
            risk(r,3),ci_text(r,5)])+r'\\')
    rows=[]
    for name,label in [('explore','Layout screen'),('test','Independent test')]:
        sample=z[name]
        if rows:
            rows.append(r'\midrule')
        rows.append(r'\multicolumn{8}{@{}l}{\emph{'+label+', '+number(sample['n'])+r' shots per design}}\\')
        for ix,r in enumerate(sample['rows']):
            if name=='test' and ix==4:
                rows.append(r'\addlinespace')
            rows.append(' & '.join([str(r['slices']),str(r['h']),str(r['g']),number(r['rank']),
                       str(r['distance']),number(r['fail']),risk(r,3),ci_text(r,3)])+r'\\')
    return values,{'si_ideal_mc.tex':'\n'.join(ideal)+'\n','si_circuit_mc.tex':'\n'.join(rows)+'\n'}


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions when reproducing the circuit samples.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Also resample both circuit and ideal memories.')
    args=parser.parse_args()
    verified(args.check)
    print('All surface simulation comparisons verified.')
