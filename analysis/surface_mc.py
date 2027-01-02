"""Generate rotated-memory circuits and project detectors for the fixed-width patch comparison."""
from collections import defaultdict, deque
from math import expm1, log, log1p
import numpy as np
import pymatching as pm
from scipy.stats import beta
import stim

BATCH = 500
T = 25


def outcome(k,n):
    """Two-sided equal-tail 95% Clopper-Pearson limits, in probability units."""
    return dict(fail=k, n=n, risk=k/n,
                interval=[float(beta.ppf(.025,k,n+1-k)) if k else 0.,
                          float(beta.ppf(.975,k+1,n-k)) if k<n else 1.])


def memory(d, rate, rounds=T):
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


def number(n):
    return f'{n:,}'.replace(',','{,}')
