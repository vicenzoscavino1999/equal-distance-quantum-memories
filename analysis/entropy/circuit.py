"""Projected law of a rotated Z memory. No DEM probabilities enter the proof."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from fractions import Fraction
import math
import stim

CIRCUIT_HASH = '94aba2c858ab8a09ce2a1dd488783c11ce35aa6060e8d758306d5fa1ffa5d59f'
P = Fraction(1, 500)

def circuit(d, rounds):
    p = float(P)
    c = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=rounds,
        after_clifford_depolarization=p, after_reset_flip_probability=p,
        before_measure_flip_probability=p, before_round_data_depolarization=p)
    if (d, rounds) == (25,25):
        assert sha256(str(c).encode()).hexdigest() == CIRCUIT_HASH
    return c

def physical(c, rounds):
    """Propagate measurement parities backwards. Project AFTER resolving Pauli effects.
    One tuple = the equally probable nonidentity alternatives of ONE physical site.
    Based on the reverse Clifford traversal in the preceding 25-round check.
    """
    ops, defs, n = [], [], 0
    for op in c.flattened():
        a = op.name
        t = [v.value for v in op.targets_copy()]
        if a in ('TICK','QUBIT_COORDS','OBSERVABLE_INCLUDE'):
            continue
        if a=='DETECTOR':
            x,y,s = map(int,op.gate_args_copy())
            defs.append(((s,y,x),[n+j for j in t]))
            continue
        if a in ('X_ERROR','DEPOLARIZE1','DEPOLARIZE2'):
            assert op.gate_args_copy() == [float(P)]
        ops.append((a,t,n))
        if a in ('M','MR'):
            n += len(t)
    assert n==c.num_measurements
    kept = sorted((y,x) for (s,y,x),_ in defs if not s)
    k = len(kept)
    lookup = {w:i for i,w in enumerate(kept)}
    assert k==len(lookup)
    all_mask = [0]*n
    labels = set()
    for (s,y,x),items in defs:
        assert ((y,x) in lookup) == ((x+y)%4==0)
        if (y,x) in lookup:
            idx = s*k+lookup[y,x]
            assert idx not in labels
            labels.add(idx)
            for m in items:
                assert 0<=m<n
                all_mask[m] ^= 1<<idx
    assert labels==set(range((rounds+1)*k))
    N = k*rounds
    mask = (1<<N)-1
    # A mask names the Z checks flipped by a local X or Z at this time.
    X = [0]*c.num_qubits
    Z = X.copy()
    locations,sites,info = Counter(),Counter(),Counter()
    def record(alts):
        q = len(alts)+1
        sites[q]+=1
        reduced = []
        for b in alts:
            a = (b & mask) ^ ((b>>N)<<(N-k))
            if b and not a: info['cancelled_by_final_xor']+=1
            if not a: info['invisible']+=1
            assert a.bit_count()<=2
            reduced.append(a)
        if any(reduced):
            # Store only the sorted multiset of signatures of this site.
            locations[tuple(sorted(reduced))]+=1
    for a,t,j in reversed(ops):
        if a in ('M','MR'):
            for i,v in enumerate(t):
                if a=='M': assert not X[v] and not Z[v]
                X[v],Z[v]=all_mask[j+i],0
        elif a=='R':
            for v in t: X[v]=Z[v]=0
        elif a=='H':
            for v in t: X[v],Z[v]=Z[v],X[v]
        elif a=='CX':
            for u,v in zip(t[::2],t[1::2]):
                X[u]^=X[v]
                Z[v]^=Z[u]
        elif a=='X_ERROR':
            for u in t: record([X[u]])
        elif a=='DEPOLARIZE1':
            for u in t: record([X[u],Z[u],X[u]^Z[u]])
        elif a=='DEPOLARIZE2':
            for u,v in zip(t[::2],t[1::2]):
                A = [0,X[u],Z[u],X[u]^Z[u]]
                B = [0,X[v],Z[v],X[v]^Z[v]]
                record([x^y for x,y in product(A,B)][1:])
        else: raise ValueError(a)
    assert not any(X+Z)
    info['nontrivial_locations'] = sum(locations.values())
    info['locations'] = sum(sites.values())
    info['alternatives'] = sum((q-1)*n for q,n in sites.items())
    return N,locations,dict(info),dict(sites)

def coords(signature):
    while signature:
        low=signature & -signature
        yield low.bit_length()-1
        signature-=low

def make_bins(n,locations,order=None):
    """The m first-hit alternatives at a site comply with m = half of kernel size."""
    pos = list(range(n)) if order is None else order
    assert sorted(pos)==list(range(n))
    bins=[Counter() for _ in range(n)]
    marginal=[Counter() for _ in range(n)]
    edges=defaultdict(Counter)
    for loc,count in locations.items():
        q=len(loc)+1
        first=Counter()
        for sig in loc:
            if sig:
                ii=tuple(coords(sig))
                edges[ii][q]+=count
                for i in ii: marginal[i][q]+=count
                first[min(pos[i] for i in ii)]+=1
        left=q
        for i,m in sorted(first.items()):
            assert left==2*m and q in (2,4,16)
            bins[i][q,m]+=count
            left-=m
    return bins,edges,marginal

def standard(counter):
    return tuple(counter[q] for q in (2,4,16))

def latent(row):
    return tuple(sum(m*n for (q,m),n in row.items() if q==typ) for typ in (2,4,16))

def signature_hash(edges):
    rows=[' '.join(map(str,(*indices,*standard(v)))) for indices,v in sorted(edges.items())]
    return sha256(('\n'.join(rows)+'\n').encode()).hexdigest()

def crosscheck_dem(c,rounds,n,edges):
    """Independent Stim path: filter by coordinates, fold by symmetric difference.
    Binary64 used only to detect disagreement, never to set an endpoint.
    """
    co=c.get_detector_coordinates()
    lookup={}
    for i,(x,y,s) in co.items():
        if (x+y)%4==0:
            lookup[i]=(min(rounds-1,int(s)),int(y),int(x))
    ranks={w:i for i,w in enumerate(sorted(set(lookup.values())))}
    assert len(ranks)==n
    dem=c.detector_error_model(decompose_errors=False,approximate_disjoint_errors=False)
    probs=defaultdict(list)
    for e in dem.flattened():
        if e.type!='error': continue
        touched=set()
        for t in e.targets_copy():
            if t.is_logical_observable_id(): continue
            assert t.is_relative_detector_id()
            if t.val in lookup:
                touched.symmetric_difference_update([ranks[lookup[t.val]]])
        if touched: probs[tuple(sorted(touched))].append(e.args_copy()[0])
    assert probs.keys()==edges.keys()
    rs=[[] for _ in range(n)]
    largest=0.
    for key,values in probs.items():
        bias=math.prod(1-2*p for p in values)
        a,b,c2=standard(edges[key])
        expected=(249/250)**a*(374/375)**(b/2)*(1871/1875)**(c2/8)
        largest=max(largest,abs(bias-expected)/2)
        rs[key[0]].append(bias)
    assert largest < 1e-12
    def h(p):
        return -p*math.log2(p)-(1-p)*math.log2(1-p) if p else 0
    value=math.fsum(h((1-math.prod(xs))/2) for xs in rs)
    return value,largest
