"""Patch inclusion (Sec. S5). Run python -B reproduce.py --only inclusion."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

import numpy as np
import scaling as S
import surface_mc as mc
from rounds.base import geometry_controls as physical

HERE = Path(__file__).resolve().parent


def signature(edge, h, g, T):
    # Detector bits are in time, layer, group order. The final bit is logical.
    mask = 0
    for v in edge:
        if v == S.L:
            mask ^= 1 << (h*g*T)
        elif v != S.R:
            t, i, k = v
            mask ^= 1 << (((t-1)*h+i-1)*g+k)
    return mask


def check_prefix(small, large, h, g, T):
    # Vertex labels (t, layer, group) already implement the zero padding.
    for edge, counts in small.items():
        assert all(x <= y for x, y in zip(counts, large[edge], strict=True)), edge
    for t in range(1, T+1):
        chain = [S.L] + [(t, i, g-1) for i in range(1, h+1)] + [S.R]
        mask = 0
        for u, v in zip(chain, chain[1:]):
            edge = tuple(sorted((u, v)))
            assert edge not in small and large[edge][1] >= 2
            mask ^= signature(edge, h, g, T)
        assert mask == 1 << (h*g*T)
    return len(small)


def nesting():
    pairs = signatures = propagated = circuits = 0
    for j in (1, 2, 3, 4, 6, 8, 12):
        h = 2*j
        for T in (1, 2, 3, 7, 25):
            for g in range(1, min(7, 32//j)+1):
                d = h*g+1
                graph = S.fold(S.geom(d, T), d, g)
                assert S.distance(graph) == h+1
                if d <= 13 and T <= 3:
                    raw, n = S.inject(d, T)
                    assert S.fold(raw, d, g) == graph
                    propagated += n
                    circuits += 1
                if g == 1:
                    first = graph
                else:
                    signatures += check_prefix(previous, graph, h, g, T)
                    pairs += 1
                if (d, T, g) == (25, 25, 3):
                    assert len(graph) == 3345
                    assert check_prefix(first, graph, h, g, T) == 753
                previous = graph
    assert (pairs, signatures, circuits, propagated) == (160, 127978, 39, 456600)
    print(f'{pairs} inclusions, {signatures} signatures, {propagated} Pauli injections on {circuits} circuits.')


def direct_counts():
    """Separate check on two 600-bit records, without the whole-layer intermediate."""
    def counts(d):
        # Back-propagation through the gates is independent of the column formula.
        actual = physical.model(d, 8, 3)
        graph = S.fold(S.geom(d, 25), d, 3, h=8)
        expected = Counter({(kind, signature(e, 8, 3, 25)): n
                            for e, row in graph.items()
                            for kind, n in zip((1, 4, 16), row, strict=True) if n})
        assert actual == expected
        assert physical.distance(actual, 600) == 9
        return actual
    small, large = counts(9), counts(25)
    assert small <= large
    extra = large-small
    assert (len(small), len(large), extra.total()) == (4860, 5028, 161224)
    for k, minimum in enumerate((78, 52, 78)):
        path = [1 << 600] + [1 << (i*3+k) for i in range(8)] + [0]
        assert min(sum(extra[t, u ^ v] for t in (1, 4, 16))
                   for u, v in zip(path, path[1:])) == minimum
    print(f'At equal width: {len(small)} and {len(large)} signature/channel pairs, {extra.total()} extra factors.')


def curve(d, h, g, T, p, z):
    """Integer joint masses, followed by knots of q times the optimal bias."""
    assert z*z == 1-16*p/15
    size = 1 << (h*g*T)
    mass = [1] + [0]*(2*size-1)
    for edge, (a, b, c) in S.fold(S.geom(d, T), d, g, h=h).items():
        assert b % 2 == c % 4 == 0
        bias = (1-2*p)**a * (1-4*p/3)**(b//2) * z**(c//4)
        rate = (1-bias)/2
        bit = signature(edge, h, g, T)
        num, rest = rate.numerator, rate.denominator-rate.numerator
        mass = [rest*m + num*mass[i ^ bit] for i, m in enumerate(mass)]
    rows = [(abs(x-y), x+y) for x, y in zip(mass[:size], mass[size:])]
    total = sum(mass)
    hits = gain = 0
    yield F(0), F(0)
    for diff, n in sorted(rows, key=lambda pair: F(*pair), reverse=True):
        hits += n
        gain += diff
        yield F(hits, total), F(gain, total)
    assert hits == total


def compare_curves(small, large, alpha):
    # Both functions are linear between consecutive knots of the joint grid.
    def values(points):
        i = 1
        for q in grid:
            while points[i][0] < q:
                i += 1
            x, a = points[i-1]
            y, b = points[i]
            yield a+(b-a)*(q-x)/(y-x)
    grid = sorted({x for curve in (small, large) for x, _ in curve if x})
    assert grid[-1] == 1
    for u, v in zip(values(small), values(large), strict=True):
        assert u > 0 and v <= alpha*u
    return len(grid)


def exact_curves():
    knots = equal = 0
    for h, g, T in [(2, 2, 1), (2, 3, 1), (2, 4, 1), (4, 2, 1), (2, 2, 2)]:
        for z in (F(63, 64), F(7, 8)):
            p = F(15, 16)*(1-z*z)
            e, D = 2*p/3, h+1
            alpha = (((1-e)**D-e**D)/((1-e)**D+e**D))**T
            small = list(curve(h*(g-1)+1, h, g-1, T, p, z))
            large = list(curve(h*g+1, h, g, T, p, z))
            knots += compare_curves(small, large, alpha)
            if g == 2:
                fine = list(curve(D, h, g, T, p, z))
                compare_curves(fine, small, F(1))
                compare_curves(fine, large, alpha)
                equal += 1
    assert (knots, equal) == (1918, 6)
    print(f'10 exact curve comparisons at {knots} joint knots and {equal} equal-width checks.')


def matching(resample):
    with np.load(HERE/'patch9.npz') as src, np.load(mc.FLAGS) as trials:
        small = src['failures']
        col = mc.SAMPLES['test'][2].index((8, 3, 1))
        large = trials['test'][:, col]
    assert small.dtype == large.dtype == np.bool_
    assert (len(small), small.sum(), len(large), large.sum()) == (500000, 1002, 50000, 4885)
    if resample:
        circuit, grid, raw = mc.memory(9, 25, .002)
        order, starts, decoder = mc.projected(circuit, grid, raw, 8, 3, 1)
        sampler = circuit.compile_detector_sampler(seed=26122035)
        digest = sha256()
        for k in range(0, len(small), 500):
            x, y = sampler.sample(500, separate_observables=True)
            digest.update(np.packbits(x, axis=1).tobytes())
            digest.update(np.packbits(y[:, 0]).tobytes())
            bits = np.bitwise_xor.reduceat(x[:, order], starts, axis=1, dtype=np.uint8)
            pred = decoder.decode_batch(np.ascontiguousarray(bits))[:, 0]
            assert np.array_equal(pred != y[:, 0], small[k:k+500])
        assert digest.hexdigest() == 'eef6cd818b86c83429995c1e10f34886e9ecb3a4cbac696159452b6b847ddc3f'
        print('Reproduced the d=9 raw sample digest and every matching outcome.')
    text = (HERE.parent/'prl_supplement.tex').read_text('utf8')
    assert rf'{small.sum():,} failures on {len(small):,} independent shots' in text
    assert rf'{large.sum():,} on the {len(large):,} test shots' in text
    assert r'\begin{lemma}[Patch inclusion]\label{lem:patch}' in text
    assert r'R_{D,h\times1}(q;p)' in text and r'R_{d_g,h\times g}(q;p)' in text
    letter = (HERE.parent/'prl_main.tex').read_text('utf8')
    assert r'Lemma~S1 in Sec.~S5' in letter
    print('Matching errors at d=9 and 25:', small.sum(), large.sum())


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--resample', action='store_true')
    args = parser.parse_args()
    nesting()
    direct_counts()
    exact_curves()
    matching(args.resample)
