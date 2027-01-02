"""Bounds and physical signatures at the final reading."""
import itertools
import math
from collections import Counter, defaultdict
from fractions import Fraction as F


def root_floor(a, degree):
    if degree == 2:
        return math.isqrt(a)
    lo, hi = 0, 1 << ((a.bit_length() + degree - 1)//degree)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if mid**degree <= a:
            lo = mid
        else:
            hi = mid
    return lo


def bracket(x, scale, degree=1):
    """Enclose x**(1/degree) as two integers in units of 1/scale."""
    a, b = x.numerator * scale**degree, x.denominator
    n = a//b if degree == 1 else root_floor(a//b, degree)
    assert n**degree*b <= a < (n+1)**degree*b
    return n, n + int(n**degree*b < a)


def closure_counts(d):
    return [(d, 2*d, c) for c in (34*d-22, 42*d-22, 38*d-26)]


def bias_sq(p, abc):
    a, b, c = abc
    assert c % 4 == 0
    return (1-2*p)**(2*a) * (1-4*p/3)**b * (1-16*p/15)**(c//4)


def weighted(d, sq, scale):
    """Complement-pair MAP error, including ties, rounded outwards."""
    n = d-2
    fields = [bracket(x, scale, 2) for x in sq]
    den = (2*scale)**d
    def side(t):
        (a,b),(c,e),(f,g) = [(scale+x[t], scale-x[1-t]) for x in fields]
        weights = [c**n]
        for _ in range(n):
            weights.append((weights[-1]//c)*e)
        return F(sum(math.comb(n,k) *
                     (min(a*f*weights[k], b*g*weights[n-k]) +
                      min(a*g*weights[k], b*f*weights[n-k]))
                     for k in range(n+1)), den)
    return side(0), side(1)


def star_fields(p):
    # A = lower-index row, B = next row, V = no row.
    a, b, v = [bias_sq(p, abc) for abc in ((0,0,16),(0,0,8),(2,0,24))]
    def h(x,y):
        return 1 - (1-x)*(1-y)/(1-x*y)
    return [[F(1), h(b,a*v)], [h(a,b*v), h(a*b,v)]]


def odd_sum(d, sq, h, scale=None):
    """Sum conditional squared Fourier coefficients on odd row sets.

    Exact on small examples. For larger d, enclose all nonnegative weights
    on one fixed grid, with outward rounding after each update.
    """
    count = (d-3)//2
    links = [[x**count for x in row] for row in h]
    def solve(side):
        base = scale or 1
        def field(x):
            return bracket(x, scale)[side] if scale else x
        def mult(x,y,z):
            if not scale:
                return x*y*z
            return (x*y*z + side*(scale**2-1))//scale**2
        l,i,r = map(field, sq)
        H = [[field(x) for x in row] for row in links]
        state = [[base,0],[0,l]]
        for w in [i]*(d-2)+[r]:
            state = [[sum(mult(state[x][s^y], H[x][y], w if y else base)
                          for x in range(2)) for s in range(2)] for y in range(2)]
        return F(state[0][1]+state[1][1], base)
    return (solve(0),solve(1)) if scale else solve(0)


def bounds(d, p, digits):
    assert d >= 3 and d % 2 and 0 < p < F(1,2)
    scale = 10**digits
    sq = [bias_sq(p,x) for x in closure_counts(d)]
    read = weighted(d, [(1-2*p)**(2*d)]*3, scale)
    closing = weighted(d, sq, scale)
    lo,hi = odd_sum(d, sq, star_fields(p), scale)
    def risk(z):
        return F(max(0,scale-z), 2*scale)
    star = risk(bracket(hi, scale, 2)[1]), risk(bracket(lo, scale, 2)[0])
    assert read[1] < closing[0]
    assert all(F(0) <= a <= b <= F(1,2) and b-a < F(1,10**20)
               for a,b in (read,closing,star))
    return read, closing, star


def display(interval, digits=12):
    scale = 10**digits
    def fmt(x):
        return f"{x//scale}.{x%scale:0{digits}d}"
    a = bracket(100*interval[0],scale)[0]
    b = bracket(100*interval[1],scale)[1]
    return f"[{fmt(a)}, {fmt(b)}]"


def synthetic_check():
    """All 2^17 assignments of a five-row circuit with one star per link."""
    d = 5
    p = (1-F(255,256)**2)*F(15,16)
    settings = closure_counts(d)
    def law(abc):
        x = bias_sq(p,abc)
        r = F(math.isqrt(x.numerator),math.isqrt(x.denominator))
        assert r*r == x
        return r.denominator+r.numerator, r.denominator-r.numerator
    variables = [(1<<k, 0, law(settings[0 if k==0 else 2 if k==d-1 else 1]))
                 for k in range(d)]
    for k in range(d-1):
        variables.extend([(1<<k,1<<k,law((0,0,16))),
                          (2<<k,1<<k,law((0,0,8))),
                          (0,1<<k,law((2,0,24)))])
    counts = [[0]*(1<<d) for _ in range(1<<(d-1))]
    def visit(t,z,u,weight):
        if t==len(variables):
            counts[u][z]+=weight
            return
        a,b,(c,e)=variables[t]
        visit(t+1,z,u,weight*c)
        visit(t+1,z^a,u^b,weight*e)
    visit(0,0,0,1)
    total = sum(map(sum,counts))
    assert total == math.prod(sum(law_) for a,b,law_ in variables)
    loss = 0
    omega = F(0)
    for row in counts:
        # Direct decoding by observation, with no input from the transfer rule.
        tab = defaultdict(lambda:[0,0])
        for z,w in enumerate(row):
            tab[(z^(z>>1)) & ((1<<(d-1))-1)][z&1] += w
        loss += sum(min(pair) for pair in tab.values())
        walsh = [sum((-1)**((s&z).bit_count())*w for z,w in enumerate(row))
                 for s in range(1<<d)]
        for s,num in enumerate(walsh):
            if s.bit_count()%2:
                omega += F(num*num, walsh[0]*total)
            if s and not (s & (s>>1)):
                assert num * walsh[0]**(s.bit_count()-1) == math.prod(
                    walsh[1<<j] for j in range(d) if (s>>j)&1)
    sq=[bias_sq(p,x) for x in settings]
    h=star_fields(p)
    assert omega == odd_sum(d,sq,h)
    low,high=odd_sum(d,sq,h,10**60)
    assert low <= omega <= high
    err=F(loss,total)
    assert (1-2*err)**2 <= omega
    print("d=5: 131072 histories, 16 prefixes, exact conditioned MAP and Fourier check OK.")


def small_check():
    """Direct posterior for each of the 2^(d-1) distinct final observations."""
    for d in (3,5,7,9,11,13):
        p = F(1,200) if d%4==3 else (1-F(255,256)**2)*F(15,16)
        for sq in ([bias_sq(p,x) for x in closure_counts(d)],[(1-2*p)**(2*d)]*3):
            pairs=[]
            for x in sq:
                r=F(math.isqrt(x.numerator),math.isqrt(x.denominator))
                assert r*r == x
                pairs.append((r.denominator+r.numerator,r.denominator-r.numerator))
            row=[pairs[0]]+[pairs[1]]*(d-2)+[pairs[2]]
            tab=defaultdict(lambda:[0,0])
            for z in range(1<<d):
                obs=(z^(z>>1)) & ((1<<(d-1))-1)
                tab[obs][z&1]+=math.prod(w[(z>>k)&1] for k,w in enumerate(row))
            err=F(sum(min(q) for q in tab.values()),math.prod(map(sum,row)))
            lo,hi=weighted(d,sq,10**60)
            assert len(tab)==1<<(d-1) and lo <= err <= hi
    # First-order exponents for the two one-row characters, then total.
    K=268+F(32*(156-32)+16*(156-16),156)
    assert F(15,K)==F(585,12004)
    print("Exact complement checks at d=3,5,7,9,11,13 OK.")
    synthetic_check()


def physical_masks(c,d,T):
    """Backpropagate raw MR and M masks, including the omitted last ancillas.

    From least significant: d final row parities, all inferred final checks,
    all T rounds of raw Z ancilla readings (not detector differences).
    """
    n=(d+1)//2
    b=(d-1)*n
    coords={i:tuple(map(int,xy)) for i,xy in c.get_final_qubit_coordinates().items()}
    end=[q.value for op in c if op.name=="M" for q in op.targets_copy()]
    assert len(end)==d*d
    X=[0]*c.num_qubits
    Z=[0]*c.num_qubits
    # Read the data portion of each final detector directly from the circuit.
    for op in c:
        if op.name=="DETECTOR":
            x,y,t=map(int,op.gate_args_copy())
            if t==T:
                bit=1<<(d+(y//2-1)*n+x//4)
                for q in op.targets_copy():
                    if -len(end) <= q.value < 0:
                        X[end[q.value]] ^= bit
    t=T
    counts=Counter()
    for op in reversed(list(c)):
        name=op.name
        if name in ("QUBIT_COORDS","TICK","DETECTOR","OBSERVABLE_INCLUDE"):
            continue
        ids=[q.value for q in op.targets_copy()]
        if name=="M":
            for q in ids:
                X[q] |= 1<<((coords[q][1]-1)//2)
        elif name=="MR":
            t-=1
            for q in ids:
                x,y=coords[q]
                X[q]=0 if (x+y)%4 else 1<<(d+(t+1)*b+(y//2-1)*n+x//4)
                Z[q]=0
        elif name=="R":
            for q in ids:
                X[q]=Z[q]=0
        elif name=="H":
            for q in ids:
                X[q],Z[q]=Z[q],X[q]
        elif name=="CX":
            for a,v in zip(ids[::2],ids[1::2]):
                X[a]^=X[v]
                Z[v]^=Z[a]
        elif name in ("X_ERROR","DEPOLARIZE1","DEPOLARIZE2"):
            kind={"X_ERROR":0,"DEPOLARIZE1":1,"DEPOLARIZE2":2}[name]
            for j in range(0,len(ids),max(1,kind)):
                sigs=[0,X[ids[j]]]
                if kind:
                    sigs += [u^Z[ids[j]] for u in sigs]
                if kind==2:
                    sigs += [u^X[ids[j+1]] for u in sigs]
                    sigs += [u^Z[ids[j+1]] for u in sigs]
                for sig in sigs[1:]:
                    counts[sig,kind]+=1
        else:
            raise AssertionError(name)
    assert t==0
    return counts


def separate_three(raw,T):
    """Enumerate all rank-two final linear row spaces modulo basis, d=3."""
    def word(v,basis):
        return sum(((v&a).bit_count()&1)<<j for j,a in enumerate(basis))
    signatures={(0,0,0)}
    for z,kind in raw:
        pre=sum(word(z>>(7+4*j),(3,12))<<(2*j) for j in range(T))
        signatures.add((pre,(z>>3)&15,z&1))
    conflict={s^t for y,s,l in signatures for w,t,m in signatures if y==w and l!=m}
    spaces=[(a,b) for a,b in itertools.combinations(range(1,16),2) if b<(a^b)]
    valid=[basis for basis in spaces if all(word(s,basis) for s in conflict)]
    assert len(spaces)==35 and valid==[(3,12),(7,11)]
    assert word(12,(3,12))==0 and word(12,(7,11))!=0


def check_leaves(g,sc,d,T):
    """Count dangling labels in the complete-prefix decoder after star grouping."""
    leaves=defaultdict(Counter)
    n=(d+1)//2
    for (a,v),abc in g.items():
        if a in (sc.L,sc.R):
            a,v=v,a
        if a[0]>=T or v not in (sc.L,sc.R) and v[0]<T:
            continue
        i=a[1]
        j=0 if v==sc.L else d if v==sc.R else v[1]
        leaves[a][max(i,j) if i!=j else 0]+=sum(abc)
    pairs=0
    for (t,i,k),cs in leaves.items():
        if t==T-1 and 0<k<n-1:
            cs[i]-=16
            cs[i+1]-=8
            cs[0]-=26
            cs[-1]=1
            assert min(cs.values())>=0
        if t<T-1 or (1<i<d-1 and 0<k<n-1):
            assert len(+cs)==1
        pairs+=math.comb(len(+cs),2)
    assert pairs <= 6*d
    return pairs


def exact_three(raw):
    """All previous raw Z readings and P at closure, d=T=3, rational noise."""
    p=F(1,200)
    # One hidden sign and ten observed bits.
    counts=defaultdict(lambda:[0,0,0])
    for (z,kind),number in raw.items():
        rows=z&7
        sig=(((z>>7)&255)<<3) | (((rows^(rows>>1))&3)<<1) | (rows&1)
        if sig:
            counts[sig][kind]+=number
    b=10**48
    def side(t):
        x=[b]+[0]*2047
        for sig,abc in counts.items():
            a=bracket(bias_sq(p,abc),b,2)
            x=[((b+a[t])*w+(b-a[1-t])*x[j^sig]+t*(2*b-1))//(2*b)
               for j,w in enumerate(x)]
        return F(sum(map(min,x[::2],x[1::2])),b)
    risk=side(0),side(1)
    assert risk[0] >= bounds(3,p,50)[1][1] and risk[1]-risk[0] < F(1,10**30)
    print("d=T=3, raw prefix + final P, MAP (%):",display(risk))


def circuit_check():
    import scaling as sc
    print("Circuit checks: d, T, all Paulis, closing, affected by separate readout,"
          " lateral visible separately, stars, paths of length two")
    for d,T in [(3,2),(3,3),(5,5),(7,7),(9,9),(11,11),(13,13)]:
        n=(d+1)//2
        b=n*(d-1)
        raw=physical_masks(sc.circuit(d,T),d,T)
        g,num=sc.inject(d,T)
        assert num==sum(raw.values()) and g==sc.geom(d,T)
        # Integrate forward detector differences, reconstruct the raw Z readings.
        from_stim=Counter()
        for (u,v),abc in g.items():
            slices=[0]*T
            for vertex in (u,v):
                if vertex not in (sc.L,sc.R):
                    t,i,k=vertex
                    for j in range(t-1,T):
                        slices[j]^=1<<((i-1)*n+k)
            rows=int(sc.L in (u,v))
            for i in range(d-1):
                parity=((slices[-1]>>(i*n))&((1<<n)-1)).bit_count()&1
                rows |= (parity^((rows>>i)&1))<<(i+1)
            sig=rows+(slices[-1]<<d)+sum(x<<(d+b*(1+t)) for t,x in enumerate(slices[:-1]))
            for kind,q in enumerate(abc):
                if q:
                    from_stim[sig,kind]+=q
        rev=Counter()
        close=[[0,0,0] for i in range(d)]
        stars=Counter()
        leak=0
        lateral=[0,0]
        choices={0}
        for (sig,kind),numalt in raw.items():
            combined=sig&((1<<(d+b*T))-1)
            if combined:
                rev[combined,kind]+=numalt
            prefix=combined>>(d+b)
            last_anc=sig>>(d+b*T)
            final=(sig>>d)&((1<<b)-1)
            rows=sig&((1<<d)-1)
            assert rows.bit_count()<=1
            if not prefix:
                if d==3:
                    choices.add(final|((rows&1)<<b))
                if rows:
                    close[rows.bit_length()-1][kind]+=numalt
                    leak+=int(bool(last_anc))*numalt
                elif final:
                    assert final.bit_count()==2
                    lateral[int(bool(last_anc))]+=numalt
            if prefix.bit_count()==1 and prefix.bit_length()>(T-2)*b:
                i,k=divmod(prefix.bit_length()-1-(T-2)*b,n)
                stars[i,k,rows,kind]+=numalt
        assert rev==from_stim
        l,i,r=closure_counts(d)
        assert list(map(tuple,close))==[l]+[i]*(d-2)+[r]
        assert leak and lateral[1] and not lateral[0]
        for j in range(d-1):
            for k in range(1,n-1):
                assert stars[j,k,1<<j,2]>=16 and stars[j,k,2<<j,2]>=8
                assert stars[j,k,0,0]>=2 and stars[j,k,0,2]>=24
        if d==3:
            conflicts={x^y^(1<<b) for x in choices for y in choices if (x^y)>>b}
            fibers={s for s in itertools.combinations(range(16),4)
                    if all((x^y) not in conflicts for x,y in itertools.combinations(s,2))}
            assert fibers=={tuple(sorted([x,x^3,x^12,x^15])) for x in range(16)}
            separate_three(raw,T)
            if T==3:
                exact_three(raw)
        print(d,T,num,sum(map(sum,close)),leak,lateral[1],(d-1)*(n-2),
              check_leaves(g,sc,d,T))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    small_check()
    print("p=1/200. Intervals in percent for measurement, closure and Fourier floor")
    for d in (25,37,49,61,97,121,241,481):
        values=bounds(d,F(1,200),60)
        if d in (121,481):
            floors = {121: ("0.0415","48.004","48.83"),
                      481: ("43.073","49.99999","49.99999995")}
            assert all(100*lo > F(limit) for (lo,_),limit in zip(values,floors[d]))
            fine=bounds(d,F(1,200),85)
            assert all(a <= c <= e <= b for (a,b),(c,e) in zip(values,fine))
        print(d,*map(display,values))
    circuit_check()


if __name__ == "__main__":
    main()
