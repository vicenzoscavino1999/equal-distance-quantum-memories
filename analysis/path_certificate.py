"""Exact five-step path test for Supplemental Sec. S3.

Direction, error label and time boundary determine each weight. We keep
integer costs as triples and use only monotone paths between paired
endpoints, so every local competitor fits in its endpoint rectangle.
"""
from fractions import Fraction as F
from functools import cache
from math import factorial, prod

# (layer, time). Index i < 8 labels a correction edge. i+8 labels an error.
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1), (1, 1), (-1, -1))
COST = (12, 13, 18, 21)
K = (60, 54, 16, 8)
SCALE = 10**12
ZERO = (0, 0, 0)


def add(a, b):
    return a[0]+b[0], a[1]+b[1], a[2]+b[2]


def price(i, x, t):
    dx, dt = STEPS[i]
    return COST[i//2], 1, 6*x+2*t+3*dx+dt


@cache
def pair(a, b):
    """Minimum lexicographic cost among coordinate-monotone paths."""
    if a == b:
        return ZERO
    x, t = a
    return min(add(price(i, x, t), pair((x+dx, t+dt), b))
               for i, (dx, dt) in enumerate(STEPS)
               if (dx == 0 or dx*(b[0]-x) > 0) and (dt == 0 or dt*(b[1]-t) > 0))


@cache
def pairing(odd):
    if not odd:
        return ZERO
    return min(add(pair(odd[0], vertex), pairing(odd[1:i]+odd[i+1:]))
               for i, vertex in enumerate(odd[1:], 1))


def extend(state):
    path, odd, labels, cost = state
    x, t = path[-1]
    for i, (dx, dt) in enumerate(STEPS):
        new = x+dx, t+dt
        if new in path:
            continue
        # Appending an error leaves the correction subset unchanged.
        yield path+(new,), odd, labels+(8+i,), cost
        boundary = odd ^ {(x, t), new}
        value = add(cost, price(i, x, t))
        if value <= pairing(tuple(sorted(boundary))):
            yield path+(new,), boundary, labels+(i,), value


def graph():
    # A cheaper replacement of any prefix would improve the whole correction.
    states = [(((0, 0),), set(), (), ZERO)]
    for _ in range(4):
        states = [nxt for state in states for nxt in extend(state)]
    ids = {s[2]: i for i, s in enumerate(states)}
    assert len(ids) == len(states)
    rows = []
    for state in states:
        path = state[0]
        t = path[-1][1]
        arcs = [(ids[key[1:]], key[-1]) for _, _, key, _ in extend(state)]
        # 0 is an interior row, +1 a lower wall, -1 an upper wall.
        feasible = [0] + [wall for wall in (1, -1)
                          if all(wall*(height-t) >= 0 for _, height in path)]
        rows.append((arcs, feasible))
    return rows


def ceil(q):
    return -(-q.numerator // q.denominator)


def taylor(u, n):
    assert 0 <= u <= 1
    return sum((-u)**k/factorial(k) for k in range(n+1))


def weights(y, b, tilt, wall):
    row = {}
    for i in range(16):
        dx, dt = STEPS[i % 8]
        if wall*dt < 0:
            continue
        kind = (i % 8)//2
        k = 134 if wall and not dt else K[kind]
        pi = (1-taylor(k*y/15, 11))/2 + F(1, 10**8)
        assert 0 < pi < F(1, 2)
        z = b**COST[kind]
        row[i] = F(tilt)**dx * ((1-pi)*z if i < 8 else pi/z)
    return row


def certify(rows, y, b, tilt, relaxed=False):
    # For the negative control include BOTH walls for EVERY suffix and
    # round down, to exhibit a growing positive vector for that operator.
    walls = (0, 1, -1)
    rounding = int if relaxed else ceil
    w = {a: {i: rounding(t*SCALE) for i, t in weights(y, b, tilt, a).items()}
         for a in walls}
    choices = [[[(j, w[a][i]) for j, i in arcs if i in w[a]]
                for a in (walls if relaxed else feasible)] for arcs, feasible in rows]

    def apply(v):
        # The maximum is over complete rows, taken AFTER summation.
        return [max(sum(v[j]*weight for j, weight in row) for row in options)
                for options in choices]

    v = [SCALE]*len(rows)
    for _ in range(40):
        mv = apply(v)
        norm = max(mv)
        v = [(s*SCALE+norm-1)//norm for s in mv]
    assert min(v) > 0
    ratios = [F(a, SCALE*z) for a, z in zip(apply(v), v)]
    if relaxed:
        lower = min(ratios)
        assert lower > F(107289, 100000)
        return dict(min_ratio=str(lower), floor_1e10=int(lower*10**10))
    upper = max(ratios)
    assert upper < 1
    return dict(max_ratio=str(upper), ceil_1e10=ceil(upper*10**10),
                v_min=min(v), v_max=max(v), y=str(y), b=str(b), tilt=tilt)


def constants():
    rows = graph()
    sizes = (len(rows), sum(len(a) for a, _ in rows),
             sum(len(feasible)-1 for _, feasible in rows))
    assert sizes == (21328, 221420, 17786)
    y, x = F(13, 1000), F(763, 10000)
    b = F(114, 125)
    warm = certify(rows, y, b, 1)
    cold = certify(rows, F(1, 1000), F(41, 50), 5)
    relaxed = certify(rows, y, b, 1, relaxed=True)
    assert warm['ceil_1e10'] == 9976238091 and cold['ceil_1e10'] == 9250593808
    assert 6001 < 5**6 and 5*y < x < 6*y == F(78, 1000)
    assert y < 26*F(1, 500) < x and 26*F(1, 500) > 3*y

    # An explicit sufficient index for bounding paths, not a crossover size.
    j = 10**12
    lam = F(998, 1000)
    assert F(warm['max_ratio']) < lam and warm['v_max'] < 15*warm['v_min']
    # The envelope slack dominates half the finite excess in intensity.
    assert 134*y/15*((1+F(1, j))/(1-y/j)-1) < F(2, 10**8)
    initial = max(sum(weights(y, b, 1, a).values()) for a in (0, 1, -1))
    assert initial < F(233, 100)
    # At most ten cross-group edges per vertex. Sum K_e <= 484.
    mixed = 1 + 10*484*y/(60*(1-y))
    assert mixed < F(21, 10)
    stretch = 15*(F(233, 100)/lam)**4
    assert lam+stretch*F(21, 10**7) < F(999, 1000)
    joint = lam+stretch*mixed/10**6

    # Even Taylor polynomial gives lower bounds for opening probabilities.
    d = 10001
    z = [1-taylor(x*k*F(d-1, d+1), 16) for k in (8, F(36, 5), F(32, 15))]
    keep = F(9999, 10000)
    margin = keep*sum(z)-keep**3*prod(z)-1
    assert z[0] > F(45, 100) and margin > F(51767, 10**8)
    print('S3 states, transitions, wall rows:', *sizes)
    print('S3 maximum ratios (units of 1e-10):', warm['ceil_1e10'], cold['ceil_1e10'])
    print('S3 relaxed minimum (units of 1e-10):', relaxed['floor_1e10'])
    print('S3 triangular margin, lower bound (units of 1e-12):', int(margin*10**12))
    return dict(states=sizes[0], transitions=sizes[1], extra_wall_rows=sizes[2],
                warm=warm, cold=cold, relaxed=relaxed, index=j,
                with_interfaces=str(joint), opening_lower_at_10001=list(map(str, z)),
                thinned_margin=str(margin), scaled_window_g6=[str(x), str(6*y)])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    constants()
