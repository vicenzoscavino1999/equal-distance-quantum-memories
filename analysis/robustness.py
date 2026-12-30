"""S4. Transfer a full-retention risk interval by counting physical faults."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
import json
from pathlib import Path
from math import comb
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rounds" / "estimates"))
import physical as phy
import geometry_controls as geometry


def rank(cols):
    basis = {}
    for x in cols:
        while x:
            i = x.bit_length()
            if i not in basis:
                basis[i] = x
                break
            x ^= basis[i]
    return len(basis)


def census(layouts):
    """Rank the map to (transmitted bits, logical bit) at each ORIGINAL site."""
    hist = [Counter() for _ in layouts]
    masks = [[0 if j < 0 else 1 << j for j in phy.intervals(layout)]
             + [1 << (25 * sum(layout))] for layout in layouts]

    @cache
    def project(x):
        out = [0] * len(layouts)
        while x:
            bit = x & -x
            i = bit.bit_length() - 1
            for j, row in enumerate(masks):
                out[j] ^= row[i]
            x ^= bit
        return tuple(out)

    def visit(m, generators):
        for counts, cols in zip(hist, zip(*(project(x) for x in generators)), strict=True):
            counts[m, rank(cols)] += 1

    # Back-propagate the full measurement sensitivities and project them.
    edges = phy.endpoints(phy.direct(visit))
    for layout, counts in zip(layouts, hist, strict=True):
        # Separately build a circuit for this layout and find image sizes with Stim.
        independent = Counter()
        assert len(set(layout)) == 1
        signatures = geometry.model(25, len(layout), layout[0], independent)
        assert counts == independent
        assert signatures == phy.tocnt(phy.compress(edges, layout), 25 * sum(layout))
        for m in (2, 4, 16):
            # The zero fibre has m / 2^rank members, including the identity.
            visible = sum((m - (m >> r)) * v for (size, r), v in counts.items() if size == m)
            assert visible == sum(v for (size, _), v in signatures.items()
                                  if size == (1 if m == 2 else m))
    return hist


def tail(n, p, k, c):
    """Enclose Pr(K>k)+c Pr(K=k) within 10^-12 by integer division."""
    assert 0 < p < 1 and 0 <= k <= n and 0 <= c <= 1
    a, b = p.numerator, p.denominator - p.numerator
    # term = choose(n,j) a^j. Horner sum through j, omitting b^(n-j).
    total = term = 1
    for j in range(1, k + 1):
        term, rem = divmod(term * (n - j + 1) * a, j)
        assert rem == 0
        total = total * b + term
    den = c.denominator * p.denominator ** n
    num = den - (c.denominator * total - c.numerator * term) * b ** (n - k)
    lo, rem = divmod(num * 10**12, den)
    return F(lo, 10**12), F(lo + bool(rem), 10**12)


def check():
    design = json.loads((phy.HERE / "design.json").read_bytes())
    stat = json.loads((phy.HERE / "stats_independent.json").read_bytes())
    ref = F(design["published"]["p"])
    assert ref == F(1, 500) and F(design["alpha_replication_per_tail"]) * 3 == F(1, 100)
    ell, u = F(stat["tau_bounds"]["1/2"]), F(stat["U"])
    assert (ell, u) == (F("0.158122"), F("0.100284"))
    layouts = [[13] * 24, design["designs"][15], design["designs"][0]]
    assert layouts[1:] == [[1] * 24, [3] * 8]
    hist = census(layouts)
    sizes = (2, 4, 16)
    all_sites = [sum(v for (size, r), v in hist[0].items() if size == m) for m in sizes]
    assert all_sites == [33074, 31225, 60000]
    active = []
    for name, h in zip(("Full", "P", "Q"), hist, strict=True):
        row = [sum(v for (size, r), v in h.items() if size == m and r > 0) for m in sizes]
        assert [x + h[m, 0] for x, m in zip(row, sizes)] == all_sites
        active.append(row)
        print(name, "site ranks (alphabet size, rank):", sorted(h.items()))
    assert active == [[16226, 15625, 60000]] * 2 + [[5442, 5625, 21425]]
    n_p, n_q = map(sum, active[1:])

    # Independent direct sum on a small example tests both tail conventions.
    for k in range(10):
        c = F(3, 8)
        s = sum(F(comb(9, j)) * ref**j * (1 - ref)**(9-j)
                * (c if j == k else 1) for j in range(k, 10))
        l, h = tail(9, ref, k, c)
        assert l <= s <= h

    left, right = F("0.00197"), F("0.00203")
    p0, pl = [tail(n_p, p, 197, F("0.2235")) for p in (ref, left)]
    q0, qr = [tail(n_q, p, 75, F("0.11")) for p in (ref, right)]
    assert p0[1] < ell and q0[0] > u
    for label, interval in zip(("P at reference", "P at left", "Q at reference", "Q at right"),
                               (p0, pl, q0, qr)):
        print(label, tuple(str(x) for x in interval))
    def directed(x, digits, upper):
        i, r = divmod(x.numerator * 10**digits, x.denominator)
        return F(i + (upper and bool(r)), 10**digits)
    xlo, yhi = directed(pl[0], 8, False), directed(qr[1], 8, True)
    assert xlo > u and yhi < ell
    # For x<1/2, (x - (1-q)/2)/q - y increases with q on (0,1].
    def gap(q):
        return min((x - (1-q)/2)/q - y for x, y in ((xlo, u), (ell, yhi)))
    q_min = F(97, 100)
    assert gap(F(1)) > F("0.0130") and gap(q_min) > F("0.0010")
    assert ell - yhi > F("0.03418")
    def fixed(x, digits):
        val = x * 10**digits
        assert val.denominator == 1
        whole, part = divmod(val.numerator, 10**digits)
        return f"{whole}.{part:0{digits}d}"
    values = {}
    for row, nums in zip(("All", "P", "Q"), (all_sites, *active[1:])):
        for name, v in zip(("Flip", "One", "Two", "Total"), [*nums, sum(nums)]):
            values["rb" + row + name] = f"{v:,}"
    values.update(rbLeft=fixed(100*left, 3), rbRight=fixed(100*right, 3),
                  rbPLower=fixed(xlo, 8), rbQUpper=fixed(yhi, 8),
                  rbPRef=fixed(directed(p0[1], 8, True), 8),
                  rbQRef=fixed(directed(q0[0], 8, False), 8),
                  rbFull=fixed(directed(100*gap(F(1)), 2, False), 2),
                  rbPartial=fixed(directed(100*gap(q_min), 2, False), 2))
    print("Certified lower bounds on the gap (percentage points):",
          values["rbFull"], "at full retention,", values["rbPartial"], "at 97%.")
    return values, {}
