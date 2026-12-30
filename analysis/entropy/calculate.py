"""Conditional entropy from symmetric physical channels and archived controls.
Run python -B calculate.py --full to reconstruct detector incidences from Stim.
All quoted entropy intervals use directed rational/integer bounds.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from math import prod, comb
from pathlib import Path
import argparse
import json

from bounds import (binary_entropy, entropy, physical_rate, rate_interval,
                    UNIT, floor, ceil, interval, success, fixed)

BASE = Path(__file__).resolve().parent


def terms(row):
    # The previous bit forms of this site have a kernel of size 2m.
    # Only sites where the next bit raises the rank are in row.
    w = F(1)
    for (q, m), n in row:
        assert q in (2, 4, 16) and 0 < m <= q//2 and not (m & (m-1))
        d = 500*(q-1)
        w *= F(d-q+2*m, d)**n
    return physical_rate(row), w


def evaluate(hist):
    a = b = x = y = F(0)
    freq = Counter()
    for row, count in hist.items():
        r,w = terms(row)
        assert 0 <= w <= 1
        lo,hi = binary_entropy(rate_interval(r))
        freq[floor(r*UNIT)] += count
        a += count*lo
        b += count*hi
        x += count*((1-w)*UNIT + w*lo)
        y += count*((1-w)*UNIT + w*hi)
    return (floor(a),ceil(b)), (floor(x),ceil(y)), freq


def direct_prefix_law(i, locations):
    # No rank, kernel or first-hit formula. Group the actual channel symbols
    # by their projected prefix. Convolve the absolute biases of the sites.
    out = Counter({F(1):F(1)})
    for masks, reps in locations.items():
        q = len(masks)+1
        d = 500*(q-1)
        groups = defaultdict(lambda: [0,0])
        groups[0][0] = 499*(q-1)
        for sig in masks:
            groups[sig & ((1<<i)-1)][(sig>>i)&1] += 1
        local = Counter()
        for a,b in groups.values():
            local[F(abs(a-b),a+b)] += F(a+b,d)
        assert sum(local.values()) == 1
        if local == {1:1}:
            continue
        for _ in range(reps):
            new = Counter()
            for u,p in out.items():
                for v,t in local.items():
                    new[u*v] += p*t
            out = new
    return out


def reconstruct(d, t, expected=None):
    from circuit import circuit, physical, make_bins
    from checks import exact_convolution
    n,locations,_,_ = physical(circuit(d,t),t)
    rows,_,_ = make_bins(n,locations)
    hist = Counter(tuple(sorted(a.items())) for a in rows)
    if expected is not None:
        assert n == 7800 and hist == expected
        return
    for i,a in enumerate(rows):
        r,w = terms(tuple(a.items()))
        target = Counter({1-2*r:w})
        target[F(0)] += 1-w
        assert direct_prefix_law(i,locations) == target
    old,new,_ = evaluate(hist)
    true = entropy(exact_convolution(n,locations))
    assert old[1] < new[0] <= new[1] < true[0]
    return dict(d=d,T=t,N=n,previous=interval(old),conditional=interval(new),
                joint=interval(true))


def control9():
    data = json.loads((BASE/'d9.json').read_bytes())
    terms9 = [1<<data['names'].index(k) for k in ('full40','parity24','nested_local')]
    counts = defaultdict(Counter)
    for batch in data['batches']:
        n = 0
        z = counts[batch['p']]
        for layer in batch['hist']:
            for hist in layer:
                assert len(hist) == 1<<len(data['names'])
                for h,count in enumerate(hist):
                    f,p,l = [bool(h&mask) for mask in terms9]
                    n += count
                    z.update(dict(N=count,full=count*f,parity=count*p,hybrid=count*l,
                                  parity_only=count*(p and not l),hybrid_only=count*(l and not p)))
        assert n == batch['n']
    assert sum(comb(40,i) for i in range(7)) == 4598479 < 1<<23
    for level,values in {10:(4000000,22,255,43,226,14),
                         15:(1000000,52,471,88,407,24),
                         20:(1000000,243,1903,457,1578,132)}.items():
        assert tuple(counts[level][k] for k in ('N','full','parity','hybrid','parity_only','hybrid_only')) == values
    return dict(counts)


def hardware(layers, groups):
    widths = Counter(j*groups//13 for j in range(13))
    assert len(widths) == groups and layers*groups == 24
    gates = layers*sum(k-1 for k in widths.values())
    return dict(per_layer=list(widths.values()),inputs=layers*13,XOR2=gates,
                depth=max((k-1).bit_length() for k in widths.values()),
                total_XOR2_26_slices=26*gates+24)


def run(full):
    content = (BASE/'certificate.json').read_bytes()
    assert sha256(content).hexdigest() == '06ab58bfae3b6ffa4d6cca6b902d4b686b59fe7a410fbc0dccb1019c484dc6e9'
    source = json.loads(content)
    hist = Counter()
    for item in source['detector_types']:
        row = tuple(sorted(((q,m),a) for q,m,a in item['sites_q_m_count']))
        assert terms(row)[0] == F(item['physical_probability'])
        hist[row] += item['multiplicity']
    assert len(hist) == 25 and sum(hist.values()) == 7800
    common = (((2,1),2),((4,2),2),((16,4),6),((16,8),8))
    assert hist[common] == 6072 and terms(common)[0] > F(1,64)
    assert 64**63 > 2*63**63 and F(6072*7,64) == F(5313,8) > 600
    assert all(0 < terms(row)[0] <= F(1,2) for row in hist)
    old,new,freq = evaluate(hist)
    assert interval(old) == source['lower_physical']
    assert F(103753,100)*UNIT < new[0] <= new[1] < F(103754,100)*UNIT
    assert 7800*UNIT < F(752,100)*new[0]
    # Success uses the original pointwise prefix bound, not the Shannon average.
    s = fixed(success(600,freq))
    assert s == source['max_success_upper_600_bits']
    report = dict(physical=interval(old),conditional=interval(new),
        gain_bits=interval((new[0]-old[1],new[1]-old[0])),
        conditional_per_round=interval((new[0]//25,-(-new[1]//25))),
        success_upper_600=s,control_d9=control9(),layers=hardware(24,1),blocks=hardware(8,3))
    if full:
        reconstruct(25,25,hist)
        report['small'] = [reconstruct(r['d'],r['T']) for r in source['exact_small']]
        for a,b in zip(report['small'],source['exact_small']):
            assert a['joint'] == b['true_entropy'] and a['previous'] == b['physical']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Regenerate physical channels and small distributions with Stim.')
    args = parser.parse_args()
    out = run(args.full)
    expected = BASE/'results.json'
    if expected.exists():
        ref = json.loads(expected.read_bytes())
        if not args.full:
            del ref['small']
        assert json.loads(json.dumps(out)) == ref
    print(json.dumps(out,indent=2,sort_keys=True))
