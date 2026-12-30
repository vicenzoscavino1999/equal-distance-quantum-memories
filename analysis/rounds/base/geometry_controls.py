"""Physical multiplicities and path lengths for the repeated circuit in Sec. S4."""
from collections import Counter, defaultdict, deque
import numpy as np
import stim

def model(d,h,g,ranks=None):
    c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=25,
        after_clifford_depolarization=1/500, after_reset_flip_probability=1/500,
        before_measure_flip_probability=1/500,before_round_data_depolarization=1/500)
    clean=stim.Circuit()
    loci=[]
    data=defaultdict(set)
    nmeas=0
    z_checks=set()
    obs=[]
    for op in c.flattened():
        name=op.name
        if name in ('TICK','QUBIT_COORDS','SHIFT_COORDS'):continue
        if name=='DETECTOR':
            x,y,t=map(int,op.gate_args_copy())
            if not t:z_checks.add((x,y))
            if (x,y) in z_checks:
                data[t,y,x]={nmeas+u.value for u in op.targets_copy()}
                assert len(data[t,y,x])==len(op.targets_copy())
        elif name=='OBSERVABLE_INCLUDE':
            obs.extend(nmeas+x.value for x in op.targets_copy())
        elif name in ('DEPOLARIZE1','DEPOLARIZE2','X_ERROR'):
            assert op.gate_args_copy()==[1/500]
            clean.append("TICK")
            loci.append((name,[e.value for e in op.targets_copy()]))
        else:
            assert name in ('H','R','M','MR','CX')
            if name in ('M','MR'):nmeas+=len(op.targets_copy())
            clean.append(op)
    def record(a):return [stim.target_rec(k-nmeas) for k in sorted(a)]
    assert nmeas==c.num_measurements and len(obs)==d
    n=(d+1)//2
    layers=sorted({y for x,y in z_checks})
    assert len(layers)==d-1
    for t in range(25):
        for y in layers[:h]:
            xx=sorted(x for x,r in z_checks if r==y)
            assert len(xx)==n
            for j in range(g):
                a=set()
                for x in xx[(j*n+g-1)//g:((j+1)*n+g-1)//g]:
                    a^=data[t,y,x]
                    if t==24:a^=data[25,y,x]
                clean.append('DETECTOR',record(a))
    clean.append('OBSERVABLE_INCLUDE',record(obs),0)
    b=25*h*g
    assert clean.num_detectors==b and clean.num_ticks==len(loci)
    # Reverse propagation by the library. Each Pauli sensitivity maps
    # physical X/Z generators to detector and logical signatures.
    maps=[defaultdict(int) for _ in loci]
    for k,region in clean.detecting_regions().items():
        v=1<<(b if k.is_logical_observable_id() else k.val)
        for t,P in region.items():
            xx,zz=P.to_numpy()
            for i in np.flatnonzero(xx):maps[t][int(i),1]|=v
            for i in np.flatnonzero(zz):maps[t][int(i),0]|=v
    cnt=Counter()
    for (op,w),sgn in zip(loci,maps,strict=True):
        if op=='X_ERROR':
            for j in w:
                if ranks is not None: ranks[2, int(bool(sgn[j,0]))]+=1
                if sgn[j,0]:cnt[1,sgn[j,0]]+=1
        else:
            k=1 if op=='DEPOLARIZE1' else 2
            for a in range(0,len(w),k):
                # Work with the image of the Pauli group, instead of injecting
                # its 3/15 individual faults. Each fibre has constant size.
                span={0}
                for j in w[a:a+k]:
                    for u in (0,1):
                        v=sgn[j,u]
                        if v and v not in span:span|={v^x for x in span}
                if ranks is not None: ranks[4**k, len(span).bit_length()-1]+=1
                z=4**k//len(span)
                for v in span:
                    if v:cnt[4**k,v]+=z
    return cnt


def distance(cnt,b):
    graph=defaultdict(set)
    for _,key in cnt:
        fl=key>>b
        m=key^((1<<b)*fl)
        ids=[]
        while m:
            code=m&-m
            ids.append(code.bit_length()-1)
            m^=code
        assert 1<=len(ids)<=2 and (len(ids)==1 or not fl)
        if len(ids)==1:ids.append(-1-fl)
        u,v=ids
        graph[u].add(v)
        graph[v].add(u)
    depth={-2:0}
    Q1=deque([-2])
    while Q1:
        u=Q1.popleft()
        for v in graph[u]:
            if v not in depth:
                depth[v]=depth[u]+1
                Q1.append(v)
    assert len(depth)==b+2
    return depth[-1]


