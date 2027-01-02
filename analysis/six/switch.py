"""Groups on every reading but the last, whole layers on the last. Same ten patches as panel.py.

The receiver sees the six-group parities of the first d-1 differences and, for the last
difference, the sum over each retained layer. The remaining transmitted bits are ignored,
so matching failures bound the optimal error from above. Sizes, trials, seeds and tails
were fixed before sampling."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pymatching as pm
from intermediate import F, L, R, M, build, one_sided, sc
from panel import PANEL, DEN, N, SIZES, cp_up

SWITCH = Path(__file__).with_name("switch.json")

LAST_SEED=731910000
BATCHES,PER_BATCH=10,2000
assert BATCHES*PER_BATCH==N
X=F(78,1000)

def closed(d,g):
    """Projected graph after summing the groups of each layer on the last slice."""
    n=d*(d-1)
    first=(d-1)*(d-1)
    def layer(v):
        return v if v>=n or v<first else first+(v-first)//g*g
    out={}
    for (i,j),abc in build(d,g).items():
        i,j=sorted((layer(i),layer(j)))
        if i!=j:
            old=out.get((i,j),(0,0,0))
            out[i,j]=tuple(p+q for p,q in zip(old,abc))
    return out

def check_graph(d,g):
    """Compare with a direct projection of the complete circuit graph."""
    def layer(v):
        return v if v in (L,R) or v[0]<d else (v[0],v[1],0)
    direct={}
    for (u,v),abc in sc.fold(sc.geom(d,d),d,g).items():
        e=frozenset((layer(u),layer(v)))
        if len(e)==2:
            direct[e]=tuple(p+q for p,q in zip(direct.get(e,(0,0,0)),abc))
    n=d*(d-1)
    def name(v):
        return L if v==n else R if v==n+1 else (v//(d-1)+1,v%(d-1)//g+1,v%(d-1)%g)
    assert direct=={frozenset((name(i),name(j))):abc for (i,j),abc in closed(d,g).items()}

def batch(z):
    d,b=z
    G=closed(d,6)
    n=d*(d-1)
    keys=sorted(G)
    used=sorted({v for e in keys for v in e if v<n})
    pos={v:i for i,v in enumerate(used)}
    m=len(used)
    pos[n],pos[n+1]=m,m+1
    U,V=np.array([[pos[i],pos[j]] for i,j in keys],dtype=np.int32).T
    probs=np.array([one_sided(G[k],X/(d+1),True) for k in keys],dtype=np.int64)/float(M)
    H=pm.Matching()
    for i,j,p in zip(U,V,probs):
        w=math.log((1-p)/p)
        if j>=m:H.add_boundary_edge(i,weight=w,fault_ids={0} if j==m else set())
        else:H.add_edge(i,j,weight=w)
    assert H.num_detectors==m and H.num_fault_ids==1
    rng=np.random.Generator(np.random.PCG64([LAST_SEED+10*d+6,b]))
    bad=np.zeros(PER_BATCH,np.uint8)
    for t in range(PER_BATCH):
        e=np.flatnonzero(rng.random(len(keys))<probs)
        s=(np.bincount(U[e],minlength=m+2)+np.bincount(V[e],minlength=m+2))&1
        bad[t]=H.decode(s[:m].astype(np.uint8))[0]!=s[m]
    return d,b,len(keys),bad

def sample(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        got=list(pool.map(batch,[(d,b) for d in SIZES[::-1] for b in range(BATCHES)]))
    rows=[]
    for d in SIZES:
        part=sorted((t for t in got if t[0]==d),key=lambda t:t[1])
        obs=np.concatenate([t[3] for t in part])
        rows.append(dict(d=d,g=6,x=str(X),n=N,seed=LAST_SEED+10*d+6,edges=part[0][2],k=int(obs.sum()),
                         digest=hashlib.sha256(obs.tobytes()).hexdigest()))
    return rows

def limits(rows):
    panel={b['d']:b for b in json.loads(PANEL.read_bytes())['bounds']}
    out=[]
    for r in rows:
        b=panel[r['d']]
        U=cp_up(r['k'])
        ratio=F(b['D_max'],DEN)/(1-2*F(U,DEN))**2
        keep=min(DEN,(ratio*DEN).__ceil__())
        out.append(dict(d=r['d'],errors=r['k'],M_max=U,gap_min=b['P_min']-U,discard_min=DEN-keep))
    return out

def table(bounds):
    pct=lambda v:f'{v//10000}.{v%10000:04d}'
    panel={b['d']:b for b in json.loads(PANEL.read_bytes())['bounds']}
    lines=[]
    for t in bounds:
        b=panel[t['d']]
        lines.append(' & '.join([str(t['d']),f"{b['erasure_crossings']:,}",f"{t['errors']:,}",f"{b['strip_errors']:,}",
            pct(b['P_min']),pct(t['M_max']),pct(b['Q_max']),
            pct(t['discard_min']) if t['discard_min'] else '---',
            pct(b['discard_min']) if b['discard_min'] else '---'])+r'\\')
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    for d in (13,25):check_graph(d,6)
    if '--sample' in sys.argv and SWITCH.exists():
        raise FileExistsError(SWITCH)
    if '--sample' in sys.argv or '--replay' in sys.argv:
        rows=sample(12 if '--sample' in sys.argv else 4)
    if '--sample' in sys.argv:
        SWITCH.write_text(json.dumps(dict(data=rows,bounds=limits(rows)),indent=1)+'\n',newline='\n')
    ref=json.loads(SWITCH.read_bytes())
    if '--replay' in sys.argv:assert rows==ref['data']
    assert [r['d'] for r in ref['data']]==list(SIZES) and all(r['n']==N for r in ref['data'])
    for r in ref['data']:
        assert r['g']==6 and F(r['x'])==X and r['seed']==LAST_SEED+10*r['d']+6
    assert limits(ref['data'])==ref['bounds']
    root=Path(__file__).resolve().parents[2]
    text=table(ref['bounds'])
    assert r'\datarows{six}' in (root/'prl_supplement.tex').read_text(encoding='utf8')
    if '--sample' in sys.argv:(root/'tables/si_six.tex').write_text(text,encoding='utf8',newline='\n')
    assert text==(root/'tables/si_six.tex').read_text(encoding='utf8')
    for t in ref['bounds']:print(t)
    print('Switched readout verified on ten patches.')
