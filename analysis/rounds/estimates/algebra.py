"""Exact stress tests of the radius, including multi-bit sites and unequal priors."""
from physical import save,F,math,BASE,json,itertools,Counter
from math import comb
def kernels(n):
    spaces=[(0,)]
    for r in range(1,n+1):
        for piv in itertools.combinations(range(n),r):
            holes=[(i,t) for i,p in enumerate(piv) for t in range(p+1,n) if t not in piv]
            for j in range(1<<len(holes)):
                B=[1<<p for p in piv]
                for k,(i,t) in enumerate(holes):
                    if j>>k&1:B[i]|=1<<t
                V=[0]
                for v in B:V+=[x^v for x in V]
                spaces.append(tuple(sorted(V)))
    assert len(spaces)==len(set(spaces))=={5:374,6:2825}[n]
    return spaces

def bayes(K,L,W):
    used=set(); rows=[]
    for i in range(len(W)):
        if i in used:continue
        masses=Counter()
        for v in K:
            a=i^v;used.add(a);masses[L[a]]+=W[a]
        z=sum(masses.values());x=z-max(masses.values())
        rows.append((F(x,z),z,x))
    a=b=0;poly=[(0,0)]
    for _,u,v in sorted(rows):
        a+=u;b+=v;poly.append((a,b))
    assert a==sum(W)
    return poly
def strict(A,B):
    # Rational comparison C_A(x)<C_B(x) at all knots of B, with common denominator.
    i=0
    for q,y in B[1:]:
        while A[i+1][0]<q:i+=1
        p,x=A[i];r,z=A[i+1]
        if (z-x)*(q-p)>=(y-x)*(r-p):return False
    return True
def radius_test(mode,correlated):
    n=6
    wt=[i.bit_count() if mode==1 else ((i&3)>0)+((i>>2)&15).bit_count() for i in range(1<<n)]
    # In the second case four binary sites and one two-bit site, simultaneous word prediction.
    L=[i&1 if mode==1 else (i&3)^((i>>2)&3) for i in range(1<<n)]
    c=[1+(i*i*13+17*i+3*i.bit_count())%7 if correlated else 1 for i in range(1<<n)]
    bar=F(1,4);Zmax=sum(co*bar**w for w,co in zip(wt,c))
    a=F(min(c),1)/Zmax;b=F(max(c),c[0])
    tally=Counter(wt)
    H={j:b*sum(v*bar**(k-j) for k,v in tally.items() if k>=j) for j in range(1,max(wt)+1)}
    ks=kernels(n);dist=[]
    for K in ks:
        dist.append(min((wt[x] for x in K if L[x]!=0),default=0))
    result=[]
    for D in range(3,max(dist)+1):
        top=min(bar,a/(2*max(H[j] for j in range(1,D))))
        sq=a/(4*b*H[D])
        if top**2>sq:
            k=10**22
            top=F(math.isqrt((sq.numerator*k*k)//sq.denominator),k)
        eps=F(999999,10**6)*top
        assert eps>0 and eps<bar and 2*max(H[j] for j in range(1,D))*eps<a and eps**2<sq
        W=[v*eps.numerator**w*eps.denominator**(max(wt)-w) for v,w in zip(c,wt)]
        assert all(a*eps**w<=F(x,sum(W))<=b*eps**w for w,x in zip(wt,W))
        A=[bayes(K,L,W) for K,d in zip(ks,dist) if d==D]
        B=[bayes(K,L,W) for K,d in zip(ks,dist) if 1<=d<=D-2]
        assert A and B
        assert all(strict(u,v) for u in A for v in B)
        result.append(dict(D=D,eps=str(eps),pairs=len(A)*len(B),vertices=len(A)*sum(len(y)-1 for y in B)))
    return result

def repetition(n,r):
    # Exact complemented pairs. Use unnormalised numerators with common denominator.
    p=r.numerator;d=r.denominator
    m=[comb(n,i)*p**i*(d-p)**(n-i) for i in range(n+1)]
    def point(j):
        if 2*j==n:return (F(1),F(2*sum(m[n-j+1:])+m[j],2*d**n))
        return (F(sum(m[:j+1])+sum(m[n-j:]),d**n),F(sum(m[n-j:]),d**n))
    return [(F(0),F(0))]+[point(j) for j in range(n//2+1)]
def at(P,q):
    for (x,y),(u,v) in zip(P,P[1:]):
        if q<=u:return y+(q-x)*(v-y)/(u-x)
    raise AssertionError
def rep_test():
    number=0
    for D in range(3,41):
        for a in (F(D),F(3*D+1,2),F(26610)):
            r=F(999999,10**6)/(D*a**(D-1))
            A=repetition(D,a*r);B=repetition(D-2,r)
            assert strict(A,B)
            number+=1
    ideal=json.loads((BASE/'data'/'distance.json').read_text())
    for case in ideal:
        b,d,r=case['b'],case['d'],F(case['r']);D=min(b+1,d)
        u=sum(comb(d,i)*r**i*(1-r)**(d-i) for i in range(1,d+1,2))
        A=repetition(D,u);lo={'all_yields':1,'90%':1,'100%':1}
        for k in range(1,D):
            B=repetition(k,r)
            if strict(A,B):lo['all_yields']=k+1
            if at(A,F(9,10))<at(B,F(9,10)):lo['90%']=k+1
            if A[-1][1]<B[-1][1]:lo['100%']=k+1
        assert lo==case['lower_distance'] and F(case['radius'])==F(1,D*d**(D-1))
    return number,len(ideal)

def crossover():
    p=F(3,250000);x=1774*p;y=38*p
    witness=repetition(25,x);helper=repetition(9,y)
    rows=[]
    for j,(q,cost) in enumerate(helper[1:]):
        # direct binomial tails, with no union bound
        k=5+2*j
        accept,err=witness[k]
        assert accept>=q and err<cost and at(witness,q)<cost
        rows.append(dict(j=j,reject_ratio=float((1-accept)/(1-q)) if q<1 else None,error_ratio=float(err/cost)))
    assert strict(witness,helper)
    saved=json.loads((BASE/'data'/'crossing.json').read_text())
    for z in saved['ratios']:
        j=z['j'];k=5+2*j;t=26-k
        if k<13:
            assert F(z['rejection'])==2*comb(25,k)*x**k/(comb(9,j+1)*y**(j+1))<1
        assert F(z['accepted_error'])==2*comb(25,t)*x**t/(comb(9,j)*y**(9-j))<1
    return rows

def counterexample():
    # A linear four-bit identity syndrome with L equal to the first physical bit.
    # A loses its one-unit advantage for specific rejection levels. Also test
    # a failure of the two-unit conclusion outside the hypotheses.
    W=[(10000-1)**(4-i.bit_count())*(10 if i in (3,5,6) else 1) for i in range(16)]
    L=[i&1 for i in range(16)]
    A=bayes([0,7],L,W);B=bayes([0,9],L,W)
    found=[(q,v,at(A,F(q))) for q,v in B[1:] if at(A,F(q))>v]
    assert found
    q,b,a=found[0]
    # Five sites with rates p,p,p,p,p**4 and L equal to bit zero.
    # A hides 1111 on sites 0..3. B hides bits 0 and 4 only.
    base=10000
    law=[]
    for u in range(32):
        law.append(math.prod(1 if u>>j&1 else base**(4 if j==4 else 1)-1 for j in range(5)))
    LA=[i&1 for i in range(32)]
    high=bayes((0,15),LA,law)[-1];low=bayes((0,17),LA,law)[-1]
    assert F(high[1],high[0])>F(low[1],low[0])
    return dict(q=float(F(q,sum(W))),R3=float(a/q),R2=float(F(b,q)),
           unequal_exponents=dict(R4=float(F(high[1],high[0])),R2=float(F(low[1],low[0]))))
if __name__=='__main__':
    d={'rep':rep_test(),'curves':crossover(),'limit':counterexample()}
    for m in (1,2):
        for co in (False,True):
            key='word%d_correlated%d'%(m,co)
            d[key]=radius_test(m,co)
            print(key,d[key],flush=True)
    save('algebra_results',d)
