"""Uniform distance for a nonlinear final word (End Matter, S2 and S3).

Readout labels are arbitrary. Conflicts come from physical locations, before
any decoding. In a signature the logical bit is just above the detector bits.
Run python -B reproduce.py --only rigidity from the root of the archive.
"""
from collections import Counter
from functools import reduce
from operator import xor

import numpy as np

from scaling import circuit

if not __debug__:
    raise SystemExit("Please run with assertions enabled.")


def xor_all(xs):
    return reduce(xor, xs, 0)


def bits(x):
    while x:
        v = x & -x
        yield v.bit_length()-1
        x ^= v


def forward(d, T, close=True, sites=None):
    """Inject a symbolic basis at every location and propagate Pauli frames forward."""
    c = circuit(d, T)
    ops = list(c)
    checks = sorted((y, x) for op in ops if op.name == 'DETECTOR'
        for x,y,z in [map(int, op.gate_args_copy())] if z == 0)
    k = len(checks)
    index = {v:i for i,v in enumerate(checks)}
    n = k*(T if close else T+1)
    qs = c.get_final_qubit_coordinates()
    X, Z = ([set() for _ in range(c.num_qubits)] for _ in range(2))
    records, sig, blocks, flips, seen = [], [], [], {}, set()
    for op in ops:
        g = op.name
        t = [q.value for q in op.targets_copy()]
        if g == 'R':
            for q in t:
                X[q],Z[q] = set(),set()
        elif g == 'H':
            for q in t:
                X[q],Z[q] = Z[q],X[q]
        elif g == 'CX':
            for u,v in zip(t[::2], t[1::2]):
                X[v] ^= X[u]
                Z[u] ^= Z[v]
        elif g in ('X_ERROR', 'DEPOLARIZE1', 'DEPOLARIZE2'):
            width = 2 if g=='DEPOLARIZE2' else 1
            for j in range(0,len(t),width):
                start = len(sig)
                for q in t[j:j+width]:
                    if g == 'X_ERROR':
                        flips[q]=len(sig)
                    X[q].add(len(sig))
                    sig.append(0)
                    if g != 'X_ERROR':
                        Z[q].add(len(sig))
                        sig.append(0)
                blocks.append((start,len(sig)))
        elif g in ('MR','M'):
            for q in t:
                records.append(X[q].copy())
                X[q],Z[q] = set(),set()
        elif g in ('DETECTOR','OBSERVABLE_INCLUDE'):
            if g=='DETECTOR':
                x,y,z = map(int,op.gate_args_copy())
                if (y,x) not in index:
                    continue
                seen.add((z,index[y,x]))
                pos = (min(z,T-1) if close else z)*k + index[y,x]
            else:
                assert op.gate_args_copy()==[0]
                pos = n
            for j in t:
                for fault in records[j]:
                    sig[fault] ^= 1<<pos
        else:
            assert g in ('QUBIT_COORDS','TICK'), g
    assert len(seen) == (T+1)*k
    # Unions here concern support only. Count one site even if both qubits change.
    edges=set()
    for start,end in blocks:
        vals=[0]
        for col in sig[start:end]:
            vals += [s^col for s in vals]
        if sites is not None:
            sites.append(vals)
        edges.update(vals)
    edges.discard(0)
    final_data = {(int((y+1)//2),int((x+1)//2)):sig[flips[q]]>>(n-k)
                  for q,(x,y) in qs.items() if x%2 and y%2}
    assert len(final_data)==d*d
    assert all(sig[flips[q]] % (1<<(n-k))==0 for q,(x,y) in qs.items() if x%2 and y%2)
    layer = [int(y//2) for y,x in checks]
    assert sorted(set(layer))==list(range(1,d))
    return k,n,layer,edges,final_data


def P(s,layer):
    return xor_all(1<<(layer[i]-1) for i in bits(s))


def mismatch(p,d):
    """Return the d-1 relative row bits b_{i+1} + b_1."""
    z = 0
    for i in range(d-1):
        z |= ((p & ((2<<i)-1)).bit_count()&1)<<i
    return z


def shifts(E,n,d):
    """Logical translations with physical cost <d. Sums on a site stay on that site."""
    seen={0}
    fr={0}
    for _ in range(1,d):
        fr={x^v for v in E for x in fr} - seen
        seen |= fr
    assert 1<<n not in seen
    return {x^(1<<n) for x in seen if x>>n}


def cost_by_site(sites,n):
    state = np.full(2<<n, 10**6, dtype=np.int32)
    state[0]=0
    ind=np.arange(len(state))
    for loc in sites:
        prev=state.copy()
        for v in set(loc)-{0}:
            state=np.minimum(state,1+prev[ind^v])
    assert max(state)<10**6
    return state


def balanced(s,layer,d):
    key=mismatch(P(s,layer),d)
    if s&1:
        return sum(1<<(i^1) for i in bits(key))
    return key


def check_ball(d, k, layer, sites, conflicts):
    """Minimize physical cost by location, including every Pauli alternative."""
    cost = cost_by_site(sites, k)
    size = 1 << k
    assert conflicts == {s for s in range(size) if cost[size+s] < d}
    labels = [balanced(s, layer, d) for s in range(size)]
    counts = Counter(labels)
    assert len(counts) == 1 << (d - 1)
    assert set(counts.values()) == {1 << (k-d+1)}
    for record in np.flatnonzero(cost <= (d - 1) // 2):
        label = labels[record % size]
        assert (label.bit_count() > (d - 1) // 2) == (record >= size)


def confirm(d,T):
    sites = [] if T == 1 else None
    k,n,layer,all_edges,cols = forward(d,T,True,sites)
    edges={s>>(n-k) for s in all_edges if s%(1<<(n-k))==0}
    physical=shifts(edges,k,d) if d<=5 else None
    # Each elementary change crosses at most one row. Infer the row
    # parities from the spatial sum of the detector differences and the mark.
    for sig in all_edges:
        mark = sig >> n
        p = xor_all(1 << (layer[v%k]-1) for v in bits(sig % (1 << n)))
        rows = (mismatch(p,d) << 1) ^ (((1 << d)-1) if mark else 0)
        assert rows.bit_count() <= 1
    if sites is not None:
        check_ball(d, k, layer, sites, physical)
    pairs=checked=0
    for i in range(1,d):
        vs=[j for j,x in enumerate(layer) if x==i]
        assert len(vs)==(d+1)//2
        for j,(v,w) in enumerate(zip(vs,vs[1:])):
            pairs+=1
            z=(1<<v)^(1<<w)
            left=2*j+1+(i%2)
            right=left+1
            # Every edge in this witness has a physical location in the last slice.
            path=[cols[r,left] for r in range(1,d+1)]
            assert set(path)<=edges and z in edges and xor_all(path)==1<<k
            assert P(z,layer)==0
            assert all(path[r]>>k==int(r==0) for r in range(d))
            assert [P(s%(1<<k),layer) for s in path[1:]]==[
                (1<<(r-1)) ^ ((1<<r) if r<d-1 else 0) for r in range(1,d)]
            # Replace either edge of the column incident to v, keeping its other end.
            for r in (i,i+1):
                assert cols[r,left]^cols[r,right]==z
                assert cols[r,right] in edges
            # Missing one edge: at least one of the two replacements is available.
            for r in range(2,d+1):
                take=i+1 if r==i else i
                assert take!=r
                walk=[cols[x,right if x==take else left] for x in range(1,d+1) if x!=r]
                assert len(walk)==d-1 and xor_all(walk)==((1<<k)^path[r-1]^z)
            # Missing two or more: one lateral edge costs at most the available slack.
            if d<=13:
                for a in range(1,1<<(d-1)):
                    u=xor_all(path[r+1] for r in bits(a))
                    comp=[path[0]]+[s for r,s in enumerate(path[1:]) if not ((a>>r)&1)]
                    assert u and len(comp)<d and xor_all(comp)==((1<<k)^u)
                    if a.bit_count()>1:
                        assert len(comp)+1<d and xor_all(comp+[z])==((1<<k)^u^z)
                    if physical is not None:
                        assert u in physical and (z^u) in physical and z not in physical
                    checked+=1
    assert pairs == (d-1)**2//2
    if d <= 13:
        assert checked == pairs * ((1 << (d-1)) - 1)
    if d == T == 25:
        assert (k, n, len(edges), pairs) == (312, 7800, 889, 288)

    # Compare the two column histories from S2. Their entire prefix is zero.
    base = xor_all(cols[i,1] for i in range(2,d+1,2))
    altered = base ^ cols[1,1]
    mark = 1 << k
    assert base < mark <= altered and cols[1,1] == mark + 1
    assert balanced(base,layer,d) == balanced(altered ^ mark,layer,d)
    assert P(base,layer) != P(altered ^ mark,layer)
    scan = f"{checked} subsets" if d <= 13 else "generator check"
    print(f"d={d}, T={T}: {pairs} neighbors, {pairs*(d-1)} single omissions, {scan}.")


def separate_control():
    """Include pairs of earlier faults whose prefix effects cancel."""
    k, n, _, edges, cols = forward(3, 1, False)
    last = {s >> k for s in shifts(edges,n,3) if s % (1 << k) == 0}
    u, z = cols[3,1] ^ cols[2,1], 12
    assert u == 1 and u in last and (u ^ z) not in last
    print("Separate readout: one required final conflict is missing.")


if __name__ == "__main__":
    for d, T in [(3,1), (3,3), (5,1), (5,5), (7,7), (9,9), (13,13), (25,25)]:
        confirm(d,T)
    separate_control()
