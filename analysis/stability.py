"""Finite checks for the stability theorem in Section S3.

Run python -B analysis/stability.py. The tests compare physical signatures,
exact finite distributions and the information bounds used in the proof.
The moment test evaluates a single row and does not simulate a large patch.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from collections import Counter, defaultdict, deque
from itertools import combinations, product
from functools import reduce
from operator import xor
import math
from math import log, e
from random import Random
import numpy as np

rng = Random(51012027)


def total(it):
    return reduce(xor,it,0)


def rref(gens):
    # Eliminate from the least significant pivot.
    p={}
    for v in gens:
        for b,r in p.items():
            if v&b:
                v^=r
        if v:
            b=v&-v
            for x in p:
                if p[x]&b:
                    p[x]^=v
            p[b]=v
    return tuple(sorted(p.values()))


def mod(x,U):
    return x^total(z for z in U if x&(z&-z))


def prepare(d, tags):
    n=(d+1)//2
    def c(i,j):
        if i==0: return 1
        if i==d: return 0
        return 2*tags[i-1][(j-(i%2))//2]
    cols=tuple(tuple(c(i,j)^c(i-1,j) for i in range(1,d+1)) for j in range(1,d+1))
    laterals={2*(row[a]^row[a-1]) for row in tags for a in range(1,n)}
    E={x for col in cols for x in col}
    pairs={(min(x,y),max(x,y)) for col,nextcol in zip(cols,cols[1:]) for x,y in zip(col,nextcol) if x!=y}
    assert laterals-{0}=={x^y for x,y in pairs}
    assert all(total(col)==1 for col in cols)
    return cols, sorted(pairs), E | (laterals-{0})


def distances(V):
    Q=deque([0])
    D={0:0}
    while Q:
        x=Q.popleft()
        for v in V:
            z=x^v
            if z not in D:
                D[z]=D[x]+1
                Q.append(z)
    return D


def shortkernel(d):
    cols,pairs,V=prepare(d,[[1<<(i*((d+1)//2)+j) for j in range((d+1)//2)] for i in range(d-1)])
    full=distances(V)
    return {x>>1:dist for x,dist in full.items() if x&1}


def contains_P(d,z):
    n=(d+1)//2
    return all(((z>>(i*n))&((1<<n)-1)).bit_count()%2==0 for i in range(d-1))


def maximal_spaces(pairs):
    seen={()}
    Q=[()]
    while Q:
        W=Q.pop()
        final=True
        for v,w in pairs:
            if mod(v,W) and mod(w,W) and mod(v^w,W):
                final=False
                U=rref(W+(v,w))
                if U not in seen:
                    seen.add(U)
                    Q.append(U)
        if final:
            yield W


def simplify(s):
    # Delete adjacent pairs starting from the right.
    s=[(i,v) for i,v in enumerate(s) if v]
    while True:
        for i in range(len(s)-2,-1,-1):
            if s[i][1]==s[i+1][1]:
                s[i:i+2]=[]
                break
        else: return s


def probe(d,tags,spaces=None):
    cols,pairs,V=prepare(d,tags)
    r=len(rref(V));k=r-d
    if spaces is None:
        spaces=maximal_spaces(pairs)
    for W in spaces:
        assert len(W)%2==0
        a=len(W)//2
        assert a<=k
        letters=[simplify(mod(x,W) for x in col) for col in cols]
        word=tuple(v for i,v in letters[0])
        assert all(tuple(v for i,v in s)==word for s in letters)
        assert total(word)==mod(1,W)
        h=len(rref(word))
        assert h>=d-a
        keep=[]
        for j,v in reversed(list(enumerate(word))):
            if mod(v,rref(word[i] for i in keep)):
                keep.append(j)
        keep.reverse()
        indices=[[s[i][0] for i in keep] for s in letters]
        assert len(keep)==h
        assert all(A.index(i)==B.index(i) for A,B in zip(indices,indices[1:]) for i in set(A)&set(B))
        yield a,h,any(I!=indices[0] for I in indices),indices



def rank_one_extra(d):
    """One representative per final kernel of excess zero or one and terminal distance d.
    Fix the first column as a basis, then the first lateral outside it as the extra bit.
    """
    C=1<<d
    target=C-1
    # Crossing the cut j changes only disjoint pairs of steps.
    cuts=[(i,j) for j in range(1,d) for i in range(1,d)
          if ((j+1-i%2)//2 > (j-i%2)//2)]
    rows=[[target^((1<<i)-1)] for i in range(1,d)]
    def visit(pos,extra,steps,nz):
        # nz counts the nonzero lateral differences beyond the first independent one.
        # At d=7 count the branches containing P analytically and skip those leaves.
        if d==7 and pos==len(cuts) and nz==0:
            return
        if pos==len(cuts):
            # target first d bits -> e, with remaining information in the other bits
            def pack(w):
                assert (w&1)==0
                return w>>1
            yield [[pack(w) for w in row] for row in rows]
            return
        i,j=cuts[pos]
        v,w=steps[i-1:i+1]
        if not extra:
            # Without an extra direction no unit vector can translate both steps to units.
            choices=[0,C]
        else:
            # The next delta is either a unit, or C + a mask of weight <=2.
            # A nonzero transition may not create a zero step. A lateral has mark zero.
            choices=options(v,w)
        for delta in choices:
            if delta==0:
                A=extra
            else:
                vals={delta,v^delta,w^delta}
                if any(u.bit_count()!=1 for u in vals if u<C):
                    continue
                A=extra|{u^C for u in vals if u>=C}
                if any((x^y).bit_count()>2 for x,y in combinations(A,2)):
                    continue
            rows[i-1].append(rows[i-1][-1]^delta)
            yield from visit(pos+1,A,steps[:i-1]+[v^delta,w^delta]+steps[i+1:],nz+int(delta not in (0,C)))
            rows[i-1].pop()
    from functools import lru_cache
    @lru_cache(None)
    def options(v,w):
        return [u for u in range(0,2*C,2) if u==0 or
                all((x.bit_count()==1 if x<C else (x^C).bit_count()<=2)
                    for x in (u,u^v,u^w))]
    yield from visit(0,set(),[1<<i for i in range(d)],0)



def physical(d):
    import last_reading as lr, scaling
    raw=lr.physical_masks(scaling.circuit(d,d),d,d)
    n=(d+1)//2
    terminal={ (w&1)^(((w>>d)&((1<<((d-1)*n))-1))<<1) for w,kind in raw }
    tags=[[1<<(n*i+j) for j in range(n)] for i in range(d-1)]
    assert terminal==prepare(d,tags)[2]|{0}
    return terminal


def geometry():
    D=shortkernel(5)
    safe={x for x,w in D.items() if w>=5}
    nn=nc=0
    P={x for x in safe if contains_P(5,x)}
    for a,b in combinations(sorted(safe-{0}),2):
        if b<(a^b) and (a^b) in safe:
            nn+=1
            nc+=a in P and b in P
    print("d5, terminal nullity 2",nn,"without P",nn-nc)
    for d in (3,5,7):
        physical(d)
        n=(d+1)//2
        out=Counter()
        kernels=set()
        for tags in rank_one_extra(d):
            cols,pairs,V=prepare(d,tags)
            extra=len(rref(V))-d
            D=distances(V)
            assert D[1]==d
            assert len(D)==1<<(d+extra)
            for col in cols:
                assert len(rref(col))==d
            # A dual row space identifies a unique kernel, including when P is absent.
            flat=sum(tags,[])
            ker_id=rref(total(1<<j for j,t in enumerate(flat) if t>>b&1) for b in range(d))
            assert ker_id not in kernels
            kernels.add(ker_id)
            has=all(not mod(((1<<n)-1)<<(i*n),ker_id) for i in range(d-1))
            ranks=[len(rref(x^row[0] for x in row)) for row in tags]
            if not has:
                assert sum(bool(r) for r in ranks)==1 and 2<=sum(ranks)<=3
            views=list(probe(d,tags))
            assert views and all(h==d-extra for a,h,b,i in views)
            out["maximal U"]+=len(views)
            out["P" if has else "non-P"]+=1
            out["k0"]+=int(not extra)
            out["drift"]+=any(b for a,h,b,i in views)
            out["rank3"]+=int(3 in ranks)
        assert out["non-P"]=={3:0,5:10,7:126}[d]
        assert out["P"]=={3:4,5:256,7:0}[d]
        print("d",d,dict(out),"(d7 excludes kernels containing P)" if d==7 else "")
    for d in (5,7,9,11,13,15):
        n=(d+1)//2
        if d>7: physical(d)
        tags=[[7,1,2]+[2]*(n-3)]+[[1<<r]*n for r in range(2,d)]
        cols,pairs,V=prepare(d,tags)
        assert len(rref(V))==d+1 and distances(V)[1]==d
        assert len(rref(x^y for x,y in pairs))==2
        views=list(probe(d,tags))
        assert all(h==d-1 for _,h,_,_ in views) and any(b for _,_,b,_ in views)
    print("Terminal support and sharp example d=5..15 OK")
    cols,_,V=prepare(3,[[3,3],[1,2]])
    assert distances({x for col in cols for x in col})[1]==3
    assert distances(V)[1]==2 and cols[0]!=cols[-1]
    print("Omitting laterals",cols,"distance 3 instead of 2")



def blocks():
    count=drift=maps=0
    for d in range(5,12,2):
        n=(d+1)//2
        for k in range(1,d//2+1):
            tags=[]
            for i in range(1,d):
                if i%2==1 and i<=2*k-1:
                    x=1<<(i-1)
                    y=1<<(d-1+(i-1)//2)
                    z=1<<i
                    tags.append([x,y]+[x^y^z]*(n-2))
                else:
                    tags.append([1<<(i-1)]*n)
            cols,pairs,V=prepare(d,tags)
            assert distances(V)[1]==d
            assert len(rref(V))==d+k and len(rref(x^y for x,y in pairs))==2*k
            maps+=1
            for a,h,moves,I in probe(d,tags):
                assert (a,h)==(k,d-k)
                count+=1
                drift+=int(moves)
    print("Independent motifs",maps,"maximal U",count,"drifting",drift)



def sharp_family():
    # Check the choices of horizontal positions and all restrictions of a
    # functional to the k planes spanned by the second steps.
    checks=0
    for k in (1,2,3,4):
        labels=list(product((0,1,2),repeat=k))
        d=2*3**k-1
        tags=[]
        for i in range(1,d):
            if i%2==1 and i<=2*k-1:
                x=1<<(i-1)
                y=1<<(d-1+(i-1)//2)
                z=1<<i
                tags.append([(x,y,x^y^z)[m[(i-1)//2]] for m in labels])
            else:
                tags.append([1<<(i-1)]*len(labels))
        cols,pairs,V=prepare(d,tags)
        assert len(rref(V))==d+k
        for i in range(k):
            R={col[2*i+1] for col in cols}
            assert len(R)==3 and total(R)==0 and 0 not in R
            assert len({col[2*i]^col[2*i+1] for col in cols})==1
        for bits in product(range(4),repeat=k):
            # X_i and Y_i occur only in the i-th plane of these second steps.
            mask=total(((b&1)<<(2*i+1))^((b>>1)<<(d+i)) for i,b in enumerate(bits))
            assert any(all((mask&col[2*i+1]).bit_count()%2==0 for i in range(k))
                       for col in cols)
            checks+=1
    print("Sharpness, restrictions of linear functionals",checks)



def subspaces(n):
    S={()}
    for a in range(1,1<<n):
        S|={rref(w+(a,)) for w in S}
    return sorted(S)


def law(rows,rhos):
    """Convolution on (U, Z), including both diagonals per star."""
    h=len(rhos)
    p=F(15,256)
    b=1-F(16,15)*p
    biases=(b*b,b,(1-2*p)**2*b**3)
    V=[(0,1<<i,r) for i,r in enumerate(rhos)]
    for j,i in enumerate(rows):
        V.extend([(1<<j,1<<i,biases[0]), (1<<j,2<<i,biases[1]), (1<<j,0,biases[2])])
    M={(0,0):1}
    den=1
    for a,c,r in V:
        D=r.denominator
        N=r.numerator
        Q=defaultdict(int)
        for (u,z),w in M.items():
            Q[u,z]+=w*(D+N)
            Q[u^a,z^c]+=w*(D-N)
        M=Q
        den*=2*D
    assert len(M)==(1<<(h+len(rows))) and sum(M.values())==den
    return M,den,biases


def posterior_square(M,i,obs):
    T=defaultdict(int)
    signed=defaultdict(int)
    for (u,z),w in M.items():
        key=obs(u,z)
        T[key]+=w
        signed[key]+=w*(1-2*((z>>i)&1))
    return sum(F(t*t,T[y]) for y,t in signed.items())/sum(T.values())


def conditional():
    spaces=subspaces(4)
    assert len(spaces)==67
    rhos=[F(2,5),F(3,8),F(1,4),F(1,3),F(1,2)]
    v=max(r*r for r in rhos)
    h=len(rhos)
    count=trials=0
    maxkl=0
    for rows in [(0,1,2,3),(0,0,1,3),(0,1,1,2)]:
        M,den,(a,b,f)=law(rows,rhos)
        N=1<<len(rows)
        A=[(a+eps*b*f)/(1+eps*a*b*f) for eps in (1,-1)]
        B=[(b+eps*a*f)/(1+eps*a*b*f) for eps in (1,-1)]
        def mean(u,i):
            return rhos[i]*math.prod((A if t==i else B)[u>>j&1]
                       for j,t in enumerate(rows) if t in (i-1,i))
        weights={u:sum(M[u,z] for z in range(1<<h)) for u in range(N)}
        Z2=Z4=0
        for u,n in weights.items():
            gamma=[mean(u,i) for i in range(h)]
            prod=[math.prod((1+g*(1-2*(z>>i&1)))/2 for i,g in enumerate(gamma))
                  for z in range(1<<h)]
            for i,g in enumerate(gamma):
                assert g*n==sum((1-2*(z>>i&1))*M[u,z] for z in range(1<<h))
            m=sum(g*g for g in gamma)
            Z2+=m*n
            Z4+=m*m*n
            kl=0
            for z in range(1<<h):
                mass=F(M[u,z],n)
                kl+=float(mass)*math.log(float(mass/prod[z]))
            assert -1e-13<=kl<=float((h-1)*v*v/(1-v)**2)+1e-13
            maxkl=max(maxkl,kl)
            count+=1
        assert 0<=Z4/den-(Z2/den)**2<=3*v*Z2/den
        for matrix in spaces:
            Y=[tuple((m&u).bit_count()%2 for m in matrix) for u in range(N)]
            for i in range(1,h-1):
                if i not in rows or i-1 not in rows:
                    continue
                low=1<<sum(t<i for t in rows)
                TB=defaultdict(int)
                SB=defaultdict(F)
                lhs=0
                for u,n in weights.items():
                    t=Y[u%low]
                    TB[t]+=n
                    SB[t]+=n*math.prod(B[u>>j&1] for j,r in enumerate(rows) if r==i-1)
                    lhs+=n*math.prod(A[u>>j&1]**2 for j,r in enumerate(rows) if r==i)
                rhs=sum(SB[t]**2/TB[t] for t in TB)
                target=rhos[i]**2*(lhs/den)*(rhs/den)
                first=posterior_square(M,i,lambda u,z:(Y[u],u//low,z>>(i+2)))
                more=posterior_square(M,i,lambda u,z:(Y[u],u//low,z>>(i+1)))
                actual=posterior_square(M,i,lambda u,z:(Y[u],z>>(i+1)))
                assert first==target and first<=more<=first+v*v/(1-v)
                assert actual<=more
                trials+=1
    assert maxkl>0
    print("Conditional products",count,"max KL (numeric) %.8g"%maxkl,
          "exact regressions",trials)



def distance_to_shift(law,delta):
    # The keys contain the prefix label and a terminal register. Flip only the latter.
    L=sum(law.values())
    return F(sum(max(0,w-law.get((s,z^delta),0)) for (s,z),w in law.items()),L)


def quotient_check():
    # Q_T = good votes modulo relations + a complementary two-dimensional space.
    # A residual event may simultaneously change both components. Include zero
    # and duplicate labels. Keep the same latent variables before measuring TV.
    rho=[F(1,16),F(1,12),F(1,8),F(1,11),F(1,13)]
    M,_den,_=law((0,1,2,3),rho)
    h=len(rho)
    b=(1<<h)-1
    labs=[(1,2,4,8,16),(0,1,2,3,3),(1,2,4,3,6),(0,0,0,0,0)]
    cnt=useful=0
    for thin in [False,True]:
        S=defaultdict(int)
        for (u,z),w in M.items():
            S[(u&3)^(u>>2) if thin else u,z]+=w
        tv0=distance_to_shift(S,b)
        for labels in labs:
            proj=[total(y for i,y in enumerate(labels) if v>>i&1) for v in range(b+1)]
            def cost(v):
                return sum((r for i,r in enumerate(rho) if v>>i&1),F(0))
            for J in ((1,2,3,4),(3,6,17,19)):
                X=[(0,0,1)]
                for v,bar in zip(J,(1,2,3,1)):
                    X=[t for r,s,num in X for t in ((r,s,2*num),(r^v,s^bar,num))]
                Q=defaultdict(int)
                prod=defaultdict(int)
                xb=defaultdict(int)
                for r,s,N in X:
                    xb[0,s]+=N
                    for (u,z),w in S.items():
                        Q[u,proj[z^r]^(s<<h)]+=w*N
                        prod[u,proj[z]^(s<<h)]+=w*N
                moved=sum(cost(r)*w for r,s,w in X)/sum(xb.values())
                discrepancy=F(sum(max(w-prod.get(key,0),0) for key,w in Q.items()),sum(Q.values()))
                assert discrepancy<=moved
                for err,eb in product((0,1,10,31),range(4)):
                    lhs=distance_to_shift(Q,proj[b^err]^(eb<<h))
                    rhs=tv0+distance_to_shift(xb,eb)+2*moved+cost(err)
                    assert lhs<=rhs
                    useful+=int(rhs<1)
                    cnt+=1
    print("Quotient TV bounds",cnt,"RHS below 1",useful)



def asymptotics():
    C=F(585,12004)
    assert 1/C==F(268,15)+F(13,5)*(2-F(23,39)**2-F(31,39)**2)
    assert F(268,15)*C==F(2613,3001)
    with localcontext() as ctx:
        ctx.prec=110
        D=Decimal
        c=D(C.numerator)/C.denominator
        for z in [-1,0,1]:
            print("offset",z,"limit %.10f"%math.exp(-z))
            for d in (121,10001,10**8+1,10**20+1,10**40+1):
                L=D(d).ln()
                p=c*(L+z)/d
                base=1-16*p/15
                rho2=(1-2*p)**(2*d)*(1-4*p/3)**(2*d)*base**((42*d-22)//4)
                a=base**4
                b=base**2
                v=(1-2*p)**4*base**6
                def f(x,y):
                    return 1-(1-x)*(1-y)/(1-x*y)
                H=f(a,b*v)*f(b,a*v)
                full=d*rho2*H**((d-3)//2)
                def lost(r):
                    return H**(-int(D(d)/L**r))
                if d>10**30:
                    assert abs(full-D(-z).exp())<D("1e-33")
                    assert abs(lost(1)-(D(776)/3001*(1+D(z)/L)).exp())<D("1e-33")
                if z==0 or d>10**30:
                    print("d",d,"d*w %.10f"%full,"ratio if d/L^2, d/L removed %.8f %.8f"%(lost(2),lost(1)))


def physical_counts():
    import last_reading as lr
    import scaling
    total=Counter()
    for d in range(5,18,2):
        T=d
        n=(d+1)//2
        b=(d-1)*n
        raw=lr.physical_masks(scaling.circuit(d,T),d,T)
        masks=Counter()
        for (w,kind),multiplicity in raw.items():
            masks[w&((1<<(d+b*T))-1),kind]+=multiplicity
        def v(i,l):
            return 1<<(d+n*(i-1)+(l-i%2)//2)
        def signature(r,l):
            return (1<<(r-1))^v(r-1,l)^v(r,l)
        def take(mask,counts):
            for kind,num in enumerate(counts):
                assert masks[mask,kind]>=num,(d,mask,kind,num,masks[mask,kind])
                masks[mask,kind] -= num
        for i in range(1,d):
            for k in range(1,n):
                z=3<<(d+(i-1)*n+k-1)
                assert masks[z,2]>=1
                total["lateral"]+=1
        for i in range(2,d):
            for l in range(2,d):
                c=28+28*((i+l)&1)
                take(signature(i,l),(1,2,c))
                total["closure"]+=1
        for i in range(2,d-1):
            for k in range(1,n-1):
                l=2*k+i%2
                prev=v(i,l)<<(b*(T-1))
                take(prev ^ signature(i,l),(0,0,16))
                take(prev ^ signature(i+1,l),(0,0,8))
                take(prev,(2,0,16))
                take(prev ^ v(i,l) ^ v(i,l-1),(0,0,8))
                assert v(i,l)^v(i,l-1)==signature(i,l)^signature(i,l-1)
                total["stars"]+=1
    print("Physical signatures propagated with Stim",dict(total))
    c=F(15,1)/(268+F(32*124+16*140,156))
    assert c==F(585,12004)
    assert F(536,15)*c>1
    print("Coefficient c* =",c,"and exponent for adjacent votes =",536*c/15)


def tag_control():
    # Enumerate all independent marks (probability 1/d) on a small patch.
    local = Random(52012027)
    d=3
    cases=0
    for j in range(30):
        r=1+j%3
        U=[1<<i for i in range(r)]
        X=[[(1<<(r+i)) | local.randrange(1<<r) for _ in range(d)] for i in range(d)]
        cost=0
        for bits in range(1<<(d*d)):
            W=rref(X[i][l] for i,l in product(range(d),repeat=2) if bits>>(d*i+l)&1)
            b=bits.bit_count()
            nn=sum(d-max(Counter(mod(v,W) for v in row).values()) for row in X)
            cost+=(d-1)**(d*d-b)*nn
        p2=d**d-(d-1)**d-d*(d-1)**(d-1)
        assert F(cost,d**(d*d))*F(p2,d**d)<=r*d
        cases+=1
    print("Expected disagreement cost, exact sum",cases, "x",1<<(d*d))


def heat(x, paths, s):
    # Each step has an independent Poisson clock of rate 1/n.
    q = np.zeros(len(x))
    q[0] = 1.
    p = -np.expm1(-2*s/len(paths))/2
    for row in paths:
        for v in row:
            q = q*(1-p) + p*q[x^v]
    return q


def kl(q, a):
    sel = q>0
    return q[sel] @ np.log(q[sel]/a[sel])


def decision_cost():
    cases = 0
    for k,m,s in product(range(1,8),range(1,7),(.035,.3,1.,4.,17.)):
        n = rng.randint(2,20)
        x = np.arange(1<<k)
        paths = []
        for _ in range(n):
            row = [rng.randrange(1<<k) for i in range(m-1)]
            v = 1
            for a in row:
                v ^= a
            paths.append(row+[v])
        q = heat(x,paths,s)
        full = heat(x,paths,2*s)
        f = np.sign(full-full[x^1])
        g = q @ f[x[:,None]^x]
        assert np.max(abs(g+g[x^1])) < 1e-9
        beta = .5*np.sum(np.abs(full-full[x^1]))
        assert abs(q @ g - beta)<1e-9
        energy = np.zeros_like(q)
        for row in paths:
            for v in row:
                energy += (g-g[x^v])**2/n
        assert np.max(energy)<=1/s+1e-9
        # Test the entropy derivative bound and the jump certificate.
        for layer in zip(*paths):
            part = heat(x,[[v] for v in layer],s)
            h = -part[part>0]@np.log(part[part>0])
            assert sum(kl(part,part[x^v]) for v in layer)/n <= h/s+1e-9
        ind = abs(g)>=.5
        for row in paths:
            z = 0
            seen = np.zeros(len(x),bool)
            for v in row:
                seen |= abs(g[x^z]-g[x^z^v]) >= 1/m-1e-10
                z ^= v
            assert z==1 and np.all(seen[ind])
        assert max(0,2*beta-1)*max(0,log(s/m)) <= log(2*m)+m*(k*log(2)/s+1/e)+1e-9
        cases += 1
    print("Energy and information bounds:",cases)



def adaptive_index():
    """Compute both divergences with a state-dependent step index."""
    cases = 0
    active = 0
    for k,m,s in product(range(2,5),(2,3,4),(.01,.1,.4,1.3)):
        x=np.arange(1<<k)
        n=9
        paths=[]
        for _ in range(n):
            row = [rng.randrange(1<<k) for _ in range(m-1)]
            row += [1 ^ int(np.bitwise_xor.reduce(row))]
            paths.append(row)
        layers = [heat(x,[[v] for v in layer],s) for layer in zip(*paths)]
        # Keep all latent contributions, including those sharing subspaces.
        grid = np.indices([len(x)]*m).reshape(m,-1)
        y=np.bitwise_xor.reduce(grid,axis=0)
        mass=np.prod([a[g] for a,g in zip(layers,grid)],axis=0)
        assert abs(mass.sum()-1)<1e-10
        q=heat(x,paths,s)
        full=heat(x,paths,2*s)
        g=q@np.sign(full-full[x^1])[x[:,None]^x]
        dk_observed,dk_latent=0.,0.
        for row in paths:
            pref = np.r_[0,np.bitwise_xor.accumulate(row[:-1])]
            jumps=np.abs(g[x[:,None]^pref]-g[x[:,None]^pref^row])
            idx=np.argmax(jumps>=1/m,axis=1)
            active += int(len(set(idx))>1)
            z=idx[y]
            latent_ref=np.prod([a[grid[i]^np.where(i<z,v,0)] for i,(a,v) in enumerate(zip(layers,row))],axis=0)/m
            dk_latent += kl(mass,latent_ref)/n
            dest = (x ^ pref[idx])+len(x)*idx
            actual=np.bincount(dest,weights=q,minlength=m*len(x))
            dk_observed += kl(actual,np.tile(q/m,m))/n
        assert dk_observed <= dk_latent + 1e-9
        budget = log(m)+m/e+sum(kl(a,a[x^v]) for row in paths for v,a in zip(row,layers))/n
        assert dk_latent<=budget+1e-9
        assert budget<=log(m)+m/e+m*k*log(2)/s+1e-9
        cases += 1
    print("Adaptive-index laws:",cases,"variable indices:",active,"of",cases*n)


def layer_rank():
    """Check D <= 2 H(F) + m including maps that omit whole-layer parities."""
    def rank(rows):
        basis={}
        for u in rows:
            while u:
                b=u.bit_length()
                if b not in basis:
                    basis[b]=u
                    break
                u^=basis[b]
        return len(basis)
    cases=0
    for d,h in product((3,5,9,17,33),(1,4,7,12)):
        for _ in range(16):
            B=[[0]]+[[rng.randrange(1<<h) for j in range((d+1)//2)] for i in range(d-1)]+[[0]]
            H=sum(rank(x^a[0] for x in a) for a in B)
            mat=[[0]*d]+[[B[i][(j-i%2)//2] for j in range(1,d+1)] for i in range(1,d)]+[[0]*d]
            nr=rng.randint((d+1)//2,d)
            J=rng.sample(range(d),nr)
            v=[[mat[i][j]^mat[i-1][j]^((1<<h) if i==1 else 0) for j in J] for i in range(1,d+1)]
            D=sum(rank(row) for row in v)
            m=max(sum(row[j]!=0 for row in v) for j in range(nr))
            assert D <= 2*H+m
            cases+=1
    print("Layer matrices and difference ranks:",cases)

def nonmaximal_diameter():
    # A maximal family of pairs need not leave diameter equal to rank.
    tags = [[1, 1, 2], [4, 4, 8], [16, 32, 62], [64, 67, 64]]
    cols, pairs, V = prepare(5, tags)
    assert (72,80) in pairs and (192,198) in pairs
    U = rref([72,80,192,198])
    assert len(rref(V)) == 8 and distances(V)[1] == 5 and len(U)==4
    assert all(not mod(x,U) or not mod(y,U) or not mod(x^y,U) for x,y in pairs)
    projected = {mod(x,U) for x in V} - {0}
    assert len(rref(projected)) == 4 and max(distances(projected).values()) == 3
    assert next(probe(5,tags,[U]))[:2] == (2,3)


def strip_count():
    # Exact spatial and temporal exit sums after choosing a path ratio 1/2.
    for a in range(1,33):
        rem = F(a+2,2**a)
        assert rem-F(a+1,2**(a+1)) == F(a+3,2**(a+1))
    for n in (3,4,6,10):
        d = 2*n-1
        for groups in range(1,n+1):
            layer = [min(groups-1, i*groups//n) for i in range(n)]
            assert set(layer)==set(range(groups))
            for depth in range(1,d):
                tags = [[1<<(i*groups+j) for j in layer] if i < depth
                        else [1<<(i*groups)]*n for i in range(d-1)]
                ranks = sum(len(rref(x^row[0] for x in row)) for row in tags)
                assert ranks == depth*(groups-1)
                assert len(rref(sum(tags,[]))) == d-1+ranks


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    geometry()
    blocks()
    sharp_family()
    nonmaximal_diameter()
    physical_counts()
    tag_control()
    conditional()
    quotient_check()
    decision_cost()
    adaptive_index()
    layer_rank()
    strip_count()
    asymptotics()
