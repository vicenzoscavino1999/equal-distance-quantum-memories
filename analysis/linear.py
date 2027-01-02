"""Entropy flow, conditional row signs and sparse recovery."""
from collections import Counter, defaultdict
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import comb, log, log1p, prod

import numpy as np


def flows():
    """Derive P,P' from independent Poisson parities, without a matrix exponential."""
    tests = 0
    worst = D(0)
    with localcontext() as ctx:
        ctx.prec = 64
        def walk(s, c, counts, z):
            p = z
            dp = [D(0)]*len(p)
            for col, k in counts.items():
                rate = c*k / counts.total()
                b = (-2*s*rate).exp()
                q, dq = (1-b)/2, rate*b
                x = [p[i ^ col]-pi for i, pi in enumerate(p)]
                dp = [d+q*(dp[i ^ col]-d)+dq*x[i] for i, d in enumerate(dp)]
                p = [pi+q*x[i] for i, pi in enumerate(p)]
            return p, dp
        sets = list(combinations_with_replacement(range(4), 4))
        sets += [(0,0,1,1,4,5), (1,2,4,8,3,7,9), (7,7,7,7,0,0,2,3,5)]
        for cols in sets:
            size = 1 << max(2, max(cols).bit_length())
            counts = Counter(cols)
            for raw in ([1]+[0]*(size-1), [1]*size,
                        [10000]+[i%3 for i in range(1, size)]):
                z = [D(x)/sum(raw) for x in raw]
                for a, s in product((D(23)/39, D(31)/39, D("0.97")),
                                    (D("0.02"), D("1.4"), D(7), D(81))):
                    p, dp = walk(s, D(1), counts, z)
                    q, dq = walk(s, a, counts, z)
                    v, dv = walk(s, a*a, counts, z)
                    states = [i for i in range(size) if p[i]]
                    f = {i:(-s*(1-a)**2/2).exp()*q[i]/p[i] for i in states}
                    w = {i:p[i]*f[i]**2 for i in states}
                    u = {i:w[i]/v[i] for i in states}
                    assert all(0<=r<=1+D("1e-53") for r in u.values())
                    dw = {i:w[i]*(-(1-a)**2+2*dq[i]/q[i]-dp[i]/p[i]) for i in states}
                    loss = {i:D(0) for i in states}
                    ov, diss = D(0), D(0)
                    # Smoothed relative entropy for the masked observation in Sec. S2.
                    eps = D(1)/101**2
                    phip = {i:(1+u[i]/eps).ln() for i in states}
                    phi = {i:(eps+u[i])*phip[i]-u[i] for i in states}
                    for i, (c, m) in product(states, counts.items()):
                        j = i ^ c
                        k = D(m)/len(cols)
                        loss[j] += k*p[i]*(f[j]-a*f[i])**2
                        ov += k*min(w[i],w[j])
                        breg = phi[i]-phi[j]-phip[j]*(u[i]-u[j])
                        assert breg >= -D("1e-55")
                        if u[i]>=eps and 2*u[j]<=u[i]:
                            assert breg >= u[i]/16
                        diss += a*a*k*v[i]*breg
                    errors = [abs(sum(dw.values())+sum(loss.values()))]
                    assert ov*(1-a)**2 <= 2*sum(loss.values())+D("1e-55")
                    dj = D(0)
                    for i in states:
                        kw = sum(w[i ^ c] for c in cols)/len(cols)
                        errors.append(abs(dw[i]-a*a*(kw-w[i])+loss[i]))
                        dj += dv[i]*phi[i]+phip[i]*(dw[i]-u[i]*dv[i])
                        diss += phip[i]*loss[i]
                    errors.append(abs(dj+diss))
                    hp1 = -sum(dv[i]*v[i].ln() for i in states)
                    hp2 = a*a*sum((v[i]-v[i^c])*(v[i]/v[i^c]).ln()
                                  for i in states for c in cols if v[i]>v[i^c])/len(cols)
                    errors.append(abs(hp1-hp2))
                    worst = max(worst,*errors)
                    tests += 1
        assert worst < D("1e-52")
    print("Poisson and smoothed KL:", tests, "tests, largest absolute residual", f"{worst:.3e}")


def overlap():
    """All possible rank-three row spaces on four independent binary stars."""
    p = F(1,500)
    z = 1-16*p/15
    rA, rB, rV = z**2, z, (1-2*p)**2*z**3
    pi = (1-rA*rB*rV)/2
    a = (rB-rA*rV)/(1-rB*rA*rV) * (1+rB*rA*rV)/(rB+rA*rV)
    def loss(q, v):
        total = F(0)
        for x in range(16):
            y = x ^ v
            if y <= x:
                continue
            j, k = x.bit_count(), y.bit_count()
            mx, my = q**j*(1-q)**(4-j), q**k*(1-q)**(4-k)
            total += mx*my/(mx+my)*(a**j-a**k)**2
        return total/(1-q+q*a*a)**4
    vals = {v:loss(pi,v) for v in range(1,16)}
    assert min(vals,key=vals.get) == 15
    assert min(vals[v] for v in vals if v.bit_count()<=2) == vals[3]
    print("Four stars, rank three, physical p=0.002, 1-W by kernel weight:",
          [float(vals[v]) for v in (1,3,7,15)])
    print("Loss ratio, best partition / overlap:", float(vals[3]/vals[15]))
    q = F(1,10**8)
    assert abs(loss(q,3)/q**2 - (1-a*a)**2) < F(1,10**6)
    assert abs(loss(q,15)/q**3 - 4*(a-a**3)**2) < F(1,10**6)


def row_spaces(n):
    for r in range(n+1):
        for piv in combinations(range(n), r):
            cells = [(i, col) for i, pos in enumerate(piv)
                     for col in range(pos+1, n) if col not in piv]
            for bits in range(1 << len(cells)):
                rows = [1 << p for p in piv]
                for k, (i, j) in enumerate(cells):
                    rows[i] |= (bits >> k & 1) << j
                yield tuple(rows)


def signs(d, p):
    """Convolve the actual conditional two-branch stars, not a product of row laws."""
    n = (d-3)//2
    nz = 1 << ((d-1)*n)
    z = 1-16*p/15
    rA, rB, rV = z*z, z, (1-2*p)**2*z**3
    rho = [(1-2*p)**d*(1-4*p/3)**d*z**(k/8)
           for k in [34*d-22]+[42*d-22]*(d-2)+[38*d-26]]
    law = np.zeros(nz << d)
    law[0] = 1
    index = np.arange(len(law))
    for i, r in enumerate(rho):
        law = (1+r)/2*law + (1-r)/2*law[index ^ (1 << i)]
    for i in range(d-1):
        for k in range(n):
            bit = 1 << (d+i*n+k)
            for v, r in ((1 << i, rA),(2 << i, rB),(0, rV)):
                law = (1+r)/2*law + (1-r)/2*law[index ^ (bit | v)]
    law = law.reshape(nz, -1)
    assert abs(law.sum()-1)<1e-12
    # Individual squared A and B weights via full enumeration.
    h = [0.,0.]
    branch = np.zeros((2,2,2))
    for x,y,v in product(range(2),repeat=3):
        branch[x^y^v,x,y] = prod((1+(-1)**a*r)/2 for a,r in zip((x,y,v),(rA,rB,rV)))
    mb = []
    for i in (0,1):
        t = branch.sum(axis=2-i)
        m = (t[:,0]-t[:,1])/t.sum(axis=1)
        h[i] = (m*m)@t.sum(axis=1)
        if i:
            mb = m
    return law, rho, n, h, mb


def ent(arr):
    vals = arr[arr>0]
    return -float(np.sum(vals*np.log(vals)))


def square(a,b):
    ok = (a+b)>0
    return np.sum((a[ok]-b[ok])**2/(a[ok]+b[ok]))


def chain(d, p, maps):
    law, rho, n, H, mb = signs(d,p)
    dU = len(law)
    u = np.arange(dU)
    wt = np.array([int(i).bit_count() for i in u])
    pm = law.sum(axis=1)
    peak, raw_violations, total = 0, 0, 0
    qmax = max(rho)**2
    for rows in maps:
        def projection(i):
            mask = (1 << (n*i))-1
            y = np.zeros(dU, dtype=int)
            for j,r in enumerate(rows):
                y ^= (wt[u & mask & r] & 1) << j
            return y
        y = projection(d-1)
        z = np.zeros((1<<len(rows),1<<d))
        np.add.at(z,y,law)
        risk = np.minimum(z,z[:,::-1]).sum()/2
        deficit = d*log(2)+ent(z.sum(axis=1))-ent(z.ravel())
        assert log(2)-ent(np.array([risk,1-risk])) <= deficit+2e-12
        cost, budget, raw_error = 0.,0.,0.
        for i in range(d):
            suffix = z.reshape(len(z),-1,2,1<<i).sum(axis=3)
            exact = square(suffix[:,:,0],suffix[:,:,1])
            cost += exact
            if i==0 or i==d-1:
                assert exact <= rho[i]**2+1e-12
                continue
            yy = projection(i)
            # Give all U layers to the right, keeping shared star correlations.
            key = yy | ((u >> (n*i)) << len(rows))
            _, key = np.unique(key,return_inverse=True)
            mix = np.zeros((key.max()+1,1<<(d-i)))
            np.add.at(mix,key,law.reshape(dU,-1,1<<i).sum(axis=2))
            inside = square(mix[:,::2],mix[:,1::2])
            k = wt[u >> (n*(i-1)) & ((1<<n)-1)]
            b = pm*mb[0]**(n-k)*mb[1]**k
            numer = np.bincount(yy,weights=b)
            denom = np.bincount(yy,weights=pm)
            ok = denom>0
            reduced = rho[i]**2*H[0]**n*np.sum(numer[ok]**2/denom[ok])
            before = square(mix[:,::2].sum(axis=1),mix[:,1::2].sum(axis=1))
            assert abs(before-reduced) < 1e-12
            assert exact <= inside+1e-12
            penalty = rho[i]**2*rho[i+1]**2/(1-rho[i+1]**2)
            assert -1e-12 <= inside-reduced <= penalty+1e-12
            peak = max(peak, (inside-reduced)/penalty)
            raw_error = max(raw_error,inside-reduced)
            budget += reduced+penalty
        raw_violations += int(raw_error>1e-11)
        assert cost <= budget + rho[0]**2 + rho[-1]**2 + 1e-11
        assert deficit <= cost/(2*(1-qmax))+1e-11
        total += 1
    print(f"d={d}, p={p}: {total} matrices. Strict gains from neighbors in {raw_violations}, "
          f"largest fraction of the error allowance {peak:.7f}")
    return total

def sign_trials():
    random = np.random.default_rng(45041)
    cases = 0
    for p in (0.002,0.01,0.04):
        cases += chain(5,p,row_spaces(4))
        # Independent signs are NOT imposed. Test collisions across all six layers.
        maps = [(),(4095,), (1,2,4,8,16,32), tuple(3<<(2*i) for i in range(6)),
                (4095,1365,2730), (1,1,1,1,1), (125,234,73,2017,2222)]
        maps += [tuple(map(int, random.integers(0,4096,size=k))) for k in range(1,7) for _ in range(8)]
        cases += chain(7,p,maps)
    assert cases==366


def fold_edges(graph, d, h, g):
    """Keep only prefix endpoints. Use a separate position mask for each slice."""
    n = (d+1)//2
    for v,w in graph:
        sig = []
        for t,r,k in (v,w):
            if 1<=t<d and 1<=r<=h:
                sig.append((t, (r-1)*g+k*g//n))
        if sig and (len(sig)==1 or sig[0]!=sig[1]):
            yield tuple(sig)


def recover_first(graph):
    """An adversarial check of the typical-list argument with cancellations."""
    d,h,g = 5,2,2
    types = sorted(set(fold_edges(graph,d,h,g)))
    histories = coincidences = invisible = 0
    for wt in range(1,4):
        for choice in combinations(types,wt):
            histories += 1
            count = Counter(v for e in choice for v in e)
            first = 0
            for e in choice:
                if e[-1][0]==1:
                    for _,k in e:
                        first ^= 1<<k
                if e[0][0]!=e[-1][0] and count[e[0]]%2==0:
                    invisible += 1
                    assert count[e[0]]>=2
            if not first:
                continue
            for end in (2,3,4):
                joint = collisions = 0
                for e in choice:
                    mask = 0
                    for t,k in e:
                        if t<=end:
                            mask ^= 1<<k
                    collisions |= joint & mask
                    joint ^= mask
                assert first & ~joint & ~collisions == 0
                coincidences += bool(first & ~joint)
    assert min(coincidences,invisible)>0
    print("First readout:",len(types),"edge types,",histories,"subsets,",
          coincidences,"cancellations,",invisible,"hidden incoming edges")


def path_test(graph):
    """Four neighboring folded layers of the d=7 graph, with time leaves."""
    # Prefix time 6, layers 2..5 with two groups per layer. Vote on row 4.
    edges = sorted({tuple((q[1]-2)*2+q[2]//2 for q in edge) for edge in graph
                    if all(t==6 and 2<=r<=5 for t,r,k in edge)})
    assert len(edges)==9
    edges += [(v,v+8) for v in range(8)]
    n = 1<<len(edges)
    vertices = defaultdict(list)
    for i,(x,y) in enumerate(edges):
        vertices[x].append((y,i))
        vertices[y].append((x,i))
    paths = set()
    def visit(start,j,seen,bits):
        if j>=8 and bits:
            if (start<12)!=(j<12) or 10<=start<14 or 10<=j<14:
                paths.add(bits)
            return
        for k,i in vertices[j]:
            if k not in seen:
                visit(start,k,seen|{k},bits|1<<i)
    for j in range(8,16):
        visit(j,j,{j},0)
    assert min(m.bit_count() for m in paths)==3
    states = np.arange(n)
    wt = np.array([x.bit_count() for x in range(n)])
    # Enumerate every disjoint family. Mark histories where the full family
    # meets the half-fault requirement. No matching or tie choices enter here.
    paths = sorted(paths)
    eligible = [2*wt[states & m]>=m.bit_count() for m in paths]
    counts = np.zeros(n,dtype=int)
    def families(start,used,feasible,num):
        for j in range(start,len(paths)):
            m = paths[j]
            if used & m:
                continue
            cond = feasible & eligible[j]
            counts[cond & (counts<num+1)] = num+1
            families(j+1,used|m,cond,num+1)
    families(0,0,np.ones(n,dtype=bool),0)
    assert max(counts)>=3
    syndrome = np.zeros(n,dtype=int)
    value = np.ones(n)
    for i,(x,y) in enumerate(edges):
        active = states >> i & 1
        syndrome ^= active*((1<<x) ^ ((1<<y)&255))
        if y<8 and (x<4)!=(y<4):
            value *= 1-2*active
        if y in (10,11):
            value *= (31/39)**active
        if y in (12,13):
            value *= (23/39)**active
    grouped = np.argsort(syndrome).reshape(256,-1)
    assert (syndrome[grouped]==np.arange(256)[:,None]).all()
    tests = ties = 0
    for z in grouped:
        winners = z[wt[z]==wt[z].min()]
        ties += len(winners)>1
        tests += len(z)*len(winners)
        lhs = (value[z,None]-value[winners])**2
        rhs = 4*value[z]**2*(9**counts[z]-1)
        assert np.all(lhs <= rhs[:,None]+1e-24)
    for tilt in (2,4):
        weights = 0.031**wt * value**tilt
        weights /= weights.sum()
        freq = sum(weights[ok].sum() for ok in eligible)
        for z in (9.,81.):
            assert log(np.sum(weights*(z**counts))) <= (z-1)*freq+1e-13
    print("Folded graph:",len(edges),"edges,",len(paths),"relevant paths,",
          n,"assignments,",ties,"syndromes with ties,",tests,"minimum comparisons")


def geometry():
    import scaling as sc
    checked = rows = 0
    for d in (5,7,9,11,13):
        raw, num = sc.inject(d,d)
        checked += num
        if d==5:
            recover_first(raw)
        if d==7:
            path_test(raw)
        s,o = Counter(),Counter()
        for (v,w),multiplicities in raw.items():
            (t,i,k),(u,j,l) = v,w
            # Build all new-event intensities by direct Pauli injection.
            if t<=0 or t>=d:
                continue
            mass = sum(c*x for c,x in zip((30,10,2),multiplicities))
            if u==t:
                assert abs(i-j)==1
                s[t,max(i,j)] += mass
            else:
                assert u==t+1
                o[t,i] += mass
        for t in range(1,d):
            assert o[t,1]==62*d+30 and o[t,d-1]==70*d+6
            for i in range(2,d-1):
                assert o[t,i]==78*d+(-2 if i%2==0 else 30)
                rows += 1
            for i in range(2,d):
                assert s[t,i]==(70*d-12 if t==1 else 60*d-24)
        # Raw T-1 time leaves on the marked side, excluding spatial factors.
        n=(d+1)//2
        assert o[d-1,1]==124*n-32
    print("Pauli alternatives:",checked,"interior outflows:",rows)


def examples():
    # Shared mask: U,V independent Bernoulli with parameter 1/4.
    def h(t):
        return -t*log(t)-(1-t)*log1p(-t)
    wrong=2*h(.25)
    true=h(.375)
    assert wrong>true
    print("Double counting by revealing both other layers:", wrong, "versus", true, "nats")
    # Unobserved Poisson count. An additive error is essential for any finite t.
    a, t = 0.8, 10.
    assert a*a*t*log(t)*np.exp(-(1-a)**2*t)>0
    # Independent identity columns with a dense law of U: the Bernoulli version
    # cannot be extrapolated uniformly by treating the count as Poisson.
    N, pi = 65536, 0.1
    tau = -log1p(-2*pi)/2
    assert a*a*N*tau*log(N*tau)>N*h(pi)
    print("Dense counterexample: scaled moment, entropy:",a*a*N*tau*log(N*tau),N*h(pi))
    # Repeating a binary row on the same nonzero increment over two times.
    assert sum((r & 1)==0 for r in range(4))/4==0.5
    assert sum((r & 1)==(s & 1)==0 for r,s in product(range(4),repeat=2))/16==0.25


def constants():
    """Rational enclosures for the log moments in the normal profile."""
    from fractions import Fraction as F
    a, b = F(23, 39)**2, F(31, 39)**2
    c = 1 / (F(268, 15) + F(13, 5) * (2-a-b))
    assert c == F(585, 12004) and 472*c > 15
    def cost(x):
        h = (1-x)/(1+x)
        low = sum(2*h**j/j for j in range(1, 81, 2))
        return low, low + 2*h**81/(81*(1-h*h))
    for i in (0,1):
        x, y = cost(a)[i], cost(b)[i]
        eta = c*(F(268,15)+F(13,5)*(a*x+b*y))
        var = c*F(13,5)*(a*x*x+b*y*y)
        assert F("0.95401011479447") < eta < F("0.95401011479448")
        assert F("0.06603244193401") < var < F("0.06603244193402")
    print("Critical coefficient, communication exponent, variance:", c, float(eta), float(var))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled.")
    constants()
    flows()
    overlap()
    sign_trials()
    examples()
    geometry()
