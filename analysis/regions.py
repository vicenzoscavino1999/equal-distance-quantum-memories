"""Fixed groups, path contraction and posterior replicas."""
from fractions import Fraction as F
from math import ceil, factorial, prod

import numpy as np


MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (-1, 1), (1, -1))
M = 10**6
K = 6
W = (235673, 223895, 122975, 87123, 253956)


def taylor(x, n):
    return sum((-x)**i / factorial(i) for i in range(n+1))


def local_checks():
    # Bounds on the limiting weights with a strict margin.
    for k, w in zip((60,54,16,8,70), W):
        assert 1-taylor(F(2*k,15*140),11) < F(w,M)**2
    assert 2*(sum(W[:4])-W[0]+W[-1]) < 2*998000
    assert F(156,60*140) < F(1,40)
    r = F(1,39)
    quiet = 18*r*r*(2-8*r)/(1-8*r)**2
    assert quiet < F(1,16)
    print("Quiet core, short-path charge:",quiet)
    # A nine-state alternative. For opposite directions give v_i the value 1/(1+w_i).
    small = [F(w,100000) for w in (21354,18805,10301,7294)]
    for k, w in zip((70,54,16,8),small):
        assert 1-taylor(F(2*k,15*200),11) < w*w
    simple = 2*sum(w/(1+w) for w in small)
    assert simple < 1
    print("One-step alternative:",float(simple))
    # gj/(gj+1+remainder) >= j/(j+1) >= 10000/10002 eventually.
    u = F(763,10000)*F(10000,10002)
    bonds = [1-taylor(u*k,16) for k in (8,F(36,5),F(32,15))]
    thin = [v*F(9999,10000) for v in bonds]
    gap = sum(thin)-prod(thin)-1
    assert gap > F("0.00051767") and bonds[0] > F(".45")
    print("Supercritical gap after thinning:",float(gap))


def walks(n):
    """All simple planar walks of length n. Leading zeroes are implicit."""
    def dfs(i,x,y,code,ymin,seen):
        if i == n:
            yield code, y == ymin
            return
        for b,(dx,dy) in enumerate(MOVES):
            pt = (x+dx,y+dy)
            if pt not in seen:
                seen.add(pt)
                yield from dfs(i+1,*pt,8*code+b,min(ymin,pt[1]),seen)
                seen.remove(pt)
    yield from dfs(0,0,0,0,0,{(0,0)})


def path_contraction():
    # At time 1 the current time must be a minimum of the stored walk.
    codes, start = zip(*walks(K))
    n = len(codes)
    index = np.full(8**K,-1,dtype=np.int32)
    index[list(codes)] = np.arange(n)
    dest = np.full((n,8),n,dtype=np.int32)
    for word,_ in walks(K+1):
        dest[index[word//8],word%8] = index[word%(8**K)]
    assert n == 89928 and np.sum(dest<n) == 550504 and np.min(dest)>=0
    first = np.array(start,dtype=bool)
    assert first.sum()==32173
    bulk = np.repeat(np.array(W[:4],dtype=np.int64),2)
    initial = bulk.copy()
    initial[:2] = W[-1]
    initial[[3,5,7]] = 0
    v = np.full(n,10**9,dtype=np.int64)
    for i in range(17):
        assert v.min()>0 and int(v.max())*max(int(bulk.sum()),int(initial.sum()))+M<2**63
        matrix = np.append(v,np.int64(0))[dest]
        row = matrix@bulk
        row[first] = np.maximum(row[first],matrix[first]@initial)
        if i<16:
            v = (row+M-1)//M
    assert int(v.max())*998000<2**63
    assert np.all(row < 998000*v) and v.max()<9*v.min()
    # Verify every final inequality independently with Python integers.
    aux = v.tolist()+[0]
    a,b = bulk.tolist(),initial.tolist()
    worst = F(0)
    for i,edges in enumerate(dest.tolist()):
        u = sum(aux[q]*k for q,k in zip(edges,a))
        if start[i]:
            u = max(u,sum(aux[q]*k for q,k in zip(edges,b)))
        assert u==int(row[i])
        if u*worst.denominator > aux[i]*M*worst.numerator:
            worst = F(u,aux[i]*M)
    print("SAW:",n,"states,",int(np.sum(dest<n)),"extensions; maximum =",worst,float(worst))


def toy_posterior():
    """Two independent conditional samples. Check exploration and its square identity.

    Measured vertices 0--1--2--3; two ports at 2 with different row marks.
    Reveal from the left, stopping after a common zero. A hidden vertex can have
    nonzero syndrome; the two restrictions must still induce the same syndrome.
    """
    from collections import defaultdict
    masks = [1, 3, 6, 12, 4, 4, 8]
    rates = [F(1,k) for k in (5,8,9,11,13,17,7)]
    mark = (1<<3)|(1<<4)
    by = defaultdict(list)
    for a in range(128):
        s,p = 0,F(1)
        for i,(mask,r) in enumerate(zip(masks,rates)):
            if (a>>i)&1:
                s ^= mask
                p *= r
            else:
                p *= 1-r
        by[s].append((a,p))
    triples = defaultdict(lambda:[0,0,0])
    union = [F(0)]*128
    common = 0
    for s,items in by.items():
        total = sum(p for _,p in items)
        for a,p in items:
            for b,q in items:
                prob = p*q/total
                union[a|b] += prob
                if a&2 and b&2:
                    common += prob
                known = 3
                if (a|b)&2:
                    known |= 4
                    if (a|b)&4:
                        known |= 8|16|32
                        if (a|b)&8:
                            known |= 64
                key = (s,known,a&known,b&known)
                first = (-1)**((a&~known&mark).bit_count())
                second = (-1)**((b&~known&mark).bit_count())
                for i,term in enumerate((1,first,first*second)):
                    triples[key][i] += term*prob
    assert sum(union)==1 and common>rates[1]**2
    assert all(p*b==a*a for p,a,b in triples.values())
    for i in range(7):
        for a in range(128):
            if not (a>>i)&1:
                union[a] += union[a|1<<i]
    for a,pr in enumerate(union):
        assert pr**2 <= prod(4*r*(1-r) for i,r in enumerate(rates) if (a>>i)&1)
    print("Replica test:",len(triples),"exploration outcomes, 128 edge subsets, positive covariance.")


def circuit_geometry():
    """Check the hidden crossing and the independent completion of omitted rows."""
    import scaling as s
    for j,g,a in ((1,2,0),(2,2,0),(2,3,0),(3,2,0),(4,3,0),(2,11,0),
                  (1,2,1),(2,2,1),(2,3,1),(2,3,2),(3,4,1),(3,4,2),(3,4,3)):
        h=2*j
        d=g*h+2*a+1
        groups=[[] for _ in range(g)]
        for pos in range((d+1)//2):
            groups[pos*g//((d+1)//2)].append(pos)
        assert groups[0]==list(range(j+1)) and max(map(len,groups))==j+1
        # For each leftover pair send one more check on both layers 1 and 2.
        extra={(i,groups[l][0]) for l in range(1,a+1) for i in (1,2)}
        assert len(extra)+g*h==d-1 and min(len(groups[l]) for l in range(a+1))>=2
        raw = s.inject(d,d)[0] if d<=13 else s.geom(d,d)
        # Keep each prefix group. Keep full-layer parity at the final reading.
        def vertex(v):
            if v in (s.L,s.R):
                return -1
            t,i,k = v
            return -1 if t==d or i>h else ((t-1)*h+i-1)*g+k*g//((d+1)//2)
        def depth(v):
            return 0 if v==s.L else d if v==s.R else v[1]
        from collections import defaultdict
        mass = defaultdict(int)
        for (u,v),abc in raw.items():
            # Retain only signatures invisible to all supplemental readings.
            if any(t<d and (i,k) in extra for t,i,k in (u,v)):
                continue
            k = (min(vertex(u),vertex(v)),max(vertex(u),vertex(v)))
            cut = max(depth(u),depth(v)) if depth(u)!=depth(v) else 0
            mass[k,cut] += s.mass15(abc)
        def inside(t,i):
            return ((t-1)*h+i-1)*g if 1<=i<=h else -1
        def k(t,i,dt,l,cut):
            pair = tuple(sorted((inside(t,i),inside(t+dt,l))))
            return mass[pair,cut]
        for t in range(2,h+2):
            for i in range(1,h+2):
                assert k(t,i-1,0,i,i)>=120*j
            if t<h+1:
                for i in range(1,h+1):
                    assert k(t,i,1,i,0)>=108*j
                for i in range(2,h+1):
                    assert k(t,i,1,i-1,i)>=32*j
        for r in range(h+2,d+1):
            assert mass[(-1,-1),r]>=20*d*(d-2)
        # All straight crossings and a zigzag with a time edge close to a complement.
        for t in range(2,h+2):
            path = [(inside(t,i-1),inside(t,i),i) for i in range(1,h+2)]
            if t<h+1:
                path[1:2] = [(inside(t,1),inside(t+1,1),0),(inside(t+1,1),inside(t,2),2)]
            path += [(-1,-1,i) for i in range(h+2,d+1)]
            syndrome=rows=0
            for u,v,i in path:
                assert mass[tuple(sorted((u,v))),i]>0
                for w in (u,v):
                    if w>=0:
                        syndrome ^= 1<<w
                if i:
                    rows ^= 1<<(i-1)
            assert syndrome==0 and rows==(1<<d)-1
            assert (rows^(rows>>1))&((1<<(d-1))-1)==0 and rows&1
        print("Geometry OK: d=T =",d,"g =",g,"extra bits =",2*a)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    local_checks()
    path_contraction()
    toy_posterior()
    circuit_geometry()
    for X in map(F,(".078",".10",".125",".15",".2",".5","1")):
        print(float(X), "necessary >=",int(X/F(".0763"))+1,"sufficient <=",ceil(140*X))
