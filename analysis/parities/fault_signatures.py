"""Check physical signatures and recompute the lower bound by convolution."""
import itertools,math
from functools import reduce
from operator import xor
from bb import *
def physical_pauli_signatures(circuit, p):
    """Map each independent noisy location to its elementary joint Pauli signatures."""
    x, z = [0]*circuit.num_qubits, [0]*circuit.num_qubits
    records, detectors = [], []
    logical = [0]*circuit.num_observables
    locations = []
    labels = 0
    for inst in circuit.flattened():
        kind = inst.name
        targets = inst.targets_copy()
        if kind in ("X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"):
            assert inst.gate_args_copy() == [p]
            arity = 2 if kind == "DEPOLARIZE2" else 1
            for i in range(0, len(targets), arity):
                first = labels
                for t in targets[i:i+arity]:
                    if kind != "Z_ERROR":
                        x[t.value] ^= 1 << labels
                        labels += 1
                    if kind != "X_ERROR":
                        z[t.value] ^= 1 << labels
                        labels += 1
                locations.append(tuple(range(first, labels)))
        elif kind in ("R", "RX"):
            for t in targets:
                x[t.value] = z[t.value] = 0
        elif kind == "CX":
            for a,b in zip(targets[::2], targets[1::2]):
                x[b.value] ^= x[a.value]
                z[a.value] ^= z[b.value]
        elif kind in ("M", "MX"):
            records.extend((x if kind == "M" else z)[t.value] for t in targets)
        elif kind in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            frame = 0
            for t in targets:
                assert t.is_measurement_record_target
                frame ^= records[t.value]
            if kind == "DETECTOR": detectors.append(frame)
            else: logical[int(inst.gate_args_copy()[0])] ^= frame
        elif kind != "TICK":
            raise ValueError(f"Unsupported circuit instruction {kind}")
    assert len(detectors) == circuit.num_detectors
    output = detectors + logical
    signatures = [sum(((mask >> i) & 1) << j for j,mask in enumerate(output)) for i in range(labels)]
    group = Counter(tuple(signatures[i] for i in loc) for loc in locations)
    return group, dict(Counter(map(len, locations)))




def direct(d,g):
    # Index by the actual detector at each of the 4 readouts.
    enc={i:q for q,pair in enumerate(g) for i in pair}
    def mask(j):
        t,i=divmod(int(j),72)
        return 1<<(36*t+enc[i])
    return [(reduce(xor,(mask(i) for i in det),0),int(l)) for det,l in zip(d.mech_dets,d.mech_obs)]
def confirm():
    old=json.loads((ROOT/'bb.json').read_bytes())
    evidence=[]
    for j,p in enumerate(P):
        target=old['results'][j]['lower_bad']
        c,d=B.model(144,float(1000*p))
        slots,locations=physical_pauli_signatures(c,float(p))
        cnt=defaultdict(Counter)
        for a,m in slots.items():
            for it in itertools.product((0,1),repeat=len(a)):
                x=reduce(xor,(u for u,v in zip(a,it) if v),0)
                if x:cnt[x][len(a)]+=m
        assert cnt==physical(c,d,float(p))
        _,H,L,_,groups,rates=scene(j)
        for group in groups:
            assert [(a>>12,a&4095)for a in signatures(H,L,group)]==direct(d,group)
        full=direct(d,groups[1])
        mask=target['genie_coordinates']
        # Polynomial dynamic programming over messages, with squared-size truncation avoided.
        a=[{(0,0):1},{},{},{}]
        for i in mask:
            m,l=full[i]
            for w in (3,2,1,0):
                a[w]={pair:c*(D-rates[i])for pair,c in a[w].items()}
                if w:
                    for (y,z),h in a[w-1].items():
                        key=(y^m,z^l)
                        a[w][key]=a[w].get(key,0)+rates[i]*h
        z=Counter()
        for w in range(4):
            z.update(a[w])
            if not w:continue
            mx=Counter()
            for (y,u),v in z.items():mx[y]=max(mx[y],v)
            r=F(sum(z.values())-sum(mx.values()),D**len(mask))
            assert int(r*10**12)==target['floor_lower_1e12'][w-1]
        assert r==F(int(target['numerator']),int(target['denominator']))
        evidence.append([str(p),sorted(locations.items()),len(cnt),len(z)])
    return evidence
