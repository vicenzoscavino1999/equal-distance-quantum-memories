"""Whole layers and strips in Figure 3 and Table S3.

Each one-sided tail has probability 1/20,000. Together with the switch
in switch.py these give 30 limits with at least 99.8% joint coverage.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from math import isqrt
from pathlib import Path
import sys

from scipy.stats import beta
from intermediate import F, run

PANEL = Path(__file__).with_name("panel.json")
BUDGET=20000
SIZES=tuple(range(13,122,12))
N=20000
assert 2*len(SIZES)*1000==BUDGET and 3*len(SIZES)*500<=BUDGET
DEN=10**6
def task(z):
    d,g=z
    return run(d,g,F(763,10000) if g==1 else F(78,1000),N,731810000+10*d+g)
def cp_up(k):
    """Round an upper Clopper--Pearson limit outwards to a millionth."""
    if k==N:
        return DEN
    # The beta quantile only proposes a point. Certify the direction by
    # summing the binomial CDF as integers over the denominator DEN**N.
    hi=math.ceil(DEN*beta.ppf(1-1/BUDGET,k+1,N-k))
    assert 0<hi<DEN
    term=(DEN-hi)**N
    cum=term
    for i in range(1,k+1):
        term,rem=divmod(term*(N-i+1)*hi,i*(DEN-hi))
        assert not rem
        cum+=term
    assert 0<cum*BUDGET<DEN**N
    return hi

def report(rows):
    out=[]
    for d in SIZES:
        a,b=sorted([r for r in rows if r['d']==d],key=lambda r:r['g'])
        assert (a['g'],b['g'])==(1,6) and a['n']==b['n']==N
        D=cp_up(N-a['k']);U=cp_up(b['k'])
        ratio=(F(D,DEN)/(1-2*F(U,DEN))**2 if U<DEN//2 else F(1))
        qmax=min(1,ratio)
        q6=(qmax*DEN).__ceil__()
        def lower(q):
            # max(0,(1-sqrt(D/(q*DEN)))/2), round down
            n=(F(D*DEN)/q).__ceil__()
            return max(0,(DEN-(isqrt(n-1)+1))//2)
        L=lower(F(1));L90=lower(F(9,10))
        result=dict(d=d,erasure_crossings=a['k'],strip_errors=b['k'],D_max=D,P_min=L,P90_min=L90,Q_max=U,
                    gap_min=L-U,retention_max=q6,discard_min=DEN-q6)
        out.append(result)
        print(result)
    return out
if __name__=='__main__':
    ref=json.loads(PANEL.read_bytes())
    if '--replay' in sys.argv:
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows=list(pool.map(task,[(d,g) for d in SIZES[::-1] for g in (1,6)]))
    else:
        rows=ref['data']
    results=report(rows)
    assert results==ref['bounds']
    assert [[t[k] for k in ('d','g','x','n','seed','edges','k','digest')] for t in rows]==[[t[k] for k in ('d','g','x','n','seed','edges','k','digest')] for t in ref['data']]
    assert {r['d'] for r in rows}==set(SIZES) and len(rows)==len(SIZES)*2
    assert len({r['seed'] for r in rows})==2*len(SIZES)
    for r in rows:
        assert r['g'] in (1,6)
        x=F(763,10000) if r['g']==1 else F(78,1000)
        assert F(r['x'])==x and F(r['p'])==x/(r['d']+1)
        assert r['seed']==731810000+10*r['d']+r['g']
    assert [b['d'] for b in results if b['P90_min']>b['Q_max']]==list(SIZES[2:])
    assert results[2]['discard_min']==247231
    print('All simultaneous bounds verified.', 'All shot digests regenerated.' if '--replay' in sys.argv else 'Archived counts used.')
