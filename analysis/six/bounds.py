"""Exact local and terminal bounds. Masks label reachable sites, not paths."""
from fractions import Fraction as F
from itertools import product
from math import factorial,prod
from collections import Counter


T=F(43956,100000)
Z=(1-2*T)/(1-T*T)
U=(1-T)*(1-Z)
EPS=F(22,100000)
DELT=F(19,100000)
def cut(x,scale=10**9):return int(x*scale)
def expneg(x,n):
    assert 0<x<2
    partial=sum((-x)**i/factorial(i) for i in range(n+1))
    assert 0<partial<1
    return partial
def opening(K,d,high=False):
    return 1-expneg(F(763*K,75000*(d+1)),23 if high else 22)

def stars():
    # Symmetric partitions via connected pairs and the all-connected event
    x,y,z=T,T,Z
    assert x+y+z-x*y*z==1
    assert x*y+y*z+z*x-2*x*y*z==(1-x)*(1-y)*(1-z)
    assert all(a+(1-a)*b*c==(1-b)*(1-c) for a,b,c in [(x,y,z),(y,x,z),(z,y,x)])
def dual(n):
    # Cells are numbered by lower-left corner, with colors fixed at both sides.
    # Use pairs of crossed sides of every lower-left triangle to form bonds
    # between upper-right faces. No additional exterior bonds are needed here.
    count=0
    for word in range(1<<((n+1)*(n-1))):
        cols=[0]+[(word>>((n+1)*i))&((1<<(n+1))-1) for i in range(n-1)]+[(1<<(n+1))-1]
        reach=[1<<i for i in range((n+1)**2)]
        for i in range(n):
            for j in range(n):
                a=(cols[i]>>j)&1
                b=(cols[i+1]>>j)&1
                c=(cols[i]>>(j+1))&1
                if a==b==c:continue
                u=(j+1)*(n+1)+i+1
                pair=[v for v,ok in [(u,b!=c),(u-1,a!=c),(u-n-1,a!=b)] if ok]
                assert len(pair)==2
                x,y=pair
                assert x<=u and x>=0 and y>=0
                reach[x]|=1<<y
                reach[y]|=1<<x
        q=((1<<(n+1))-1)<<(n*(n+1));seen=0
        while q:
            v=q&-q;seen|=v
            q=(q | reach[v.bit_length()-1])&~seen
        assert seen&((1<<(n+1))-1)
        count+=1
    return count

def partitions(m,r=0,labels=()):
    # The block of L is 0. All partitions of m sites and one marked terminal.
    if len(labels)==m:yield labels
    else:
        for k in range(r+2):yield from partitions(m,max(k,r),labels+(k,))
def boundary(m,d):
    # Round physical rates down to seven places. Check every partition of
    # the right boundary and L after revealing the interior, not just singletons.
    grid=10**7
    b,e,rf=[F(cut(opening(k,d),grid),grid) for k in (54*d+22,68*d-32,126*d-52)]
    s=(T-b)/(1-b)
    passive,active=s.denominator-s.numerator,s.numerator
    lhs=F('.903') if d==481 else F('.904')
    # Numerators over common denominators for terminal unions.
    ref=[1-T]+[U]*(m-2)+[U**2]
    actual=[1-e]*(m-1)+[1-rf]
    def numerators(closed):
        denominator=prod(p.denominator for p in closed)
        return denominator,[denominator-prod(p.numerator if bits>>i&1 else p.denominator
                                              for i,p in enumerate(closed)) for bits in range(1<<m)]
    da,ya=numerators(actual)
    di,yi=numerators(ref)
    den=di*s.denominator**(m-1)
    count=nonzero=0;worst=F(10);worstcase=None
    def assess(labels):
        blocks=[0]*(max(labels)+1)
        for i,k in enumerate(labels):blocks[k]|=1<<i
        if not blocks[0]:return 0,0
        # At a branch an independent boost either merges two blocks or is absent.
        # Redundant edges leave the partition unchanged.
        def rec(index,labels,blocks):
            if index==m-1:return yi[blocks[0]]
            a,b=sorted((labels[index],labels[index+1]))
            if a==b:return s.denominator*rec(index+1,labels,blocks)
            merged=blocks.copy()
            merged[a]|=merged[b];merged[b]=0
            return (passive*rec(index+1,labels,blocks)+
                    active*rec(index+1,tuple(a if y==b else y for y in labels),merged))
        return ya[blocks[0]],rec(0,labels,blocks)
    for labels in partitions(m):
        count+=1
        aa,bb=assess(labels)
        if not bb:assert not aa;continue
        nonzero+=1
        assert aa*den*lhs.denominator>=bb*da*lhs.numerator
        if aa*den*worst.denominator<worst.numerator*bb*da:
            worst=F(aa*den,bb*da);worstcase=labels
    # A stronger factor based on the accesses alone is false under this conditioning.
    # Six sites apart from the central one form two connected flanks of three each.
    if m==7:
        A,B=assess((1,1,1,0,2,2,2))
        counter=F(A*den,B*da)
        assert counter==e/(1-U*(1-s*(1-(1-T)*U**2))*(1-s*(1-U**4)))
        assert counter<e/(1-U)
    return dict(d=d,sites=m,cases=count,nonzero=nonzero,smallest_down_e9=cut(worst),
                worst=list(worstcase),simple_example_down_e9=cut(counter) if m==7 else None)

def run():
    stars()
    assert 0<Z-DELT<Z<1
    tv=482**2*(2*EPS**2/(4*(T-EPS)*(1-T))+DELT**2/(4*(Z-DELT)*(1-Z)))
    assert tv<F('.039316')<F(1,25)
    # At d=infinity; at the other endpoint and in the interval use concavity.
    assert 1-expneg(F(763*114,150000),22)>T
    assert 1-expneg(F(763*32,150000),22)>Z
    min_pair=F(1)
    for d in range(481,722):
        a,b,c,f,e,lf,rf,G=[opening(k,d) for k in (60*d-24,54*d+22,16*d-16,8*d-8,68*d-32,118*d-44,126*d-52,134*d-44)]
        lam=F(482,d+1) if d<721 else F(0)
        t=T-EPS*lam;z=Z-DELT*lam
        # Reconstruct the joint law by enumerating all 8 triangle states.
        for state in (1,2,3,4):
            def win(A,B):
                return [None,A,B,A or B,A and B][state]
            phys=sum(prod(p if bit else 1-p for p,bit in zip((a,b,f),bits))
                     for bits in product((0,1),repeat=3)
                     if win(bits[0] or bits[1] and bits[2],bits[1] or bits[0] and bits[2]))
            ref=sum(prod(t if bit else 1-t for bit in bits) for bits in product((0,1),repeat=2) if win(*bits))
            assert phys>ref
            min_pair=min(min_pair,phys-ref)
        assert c>z
        assert G>1-(1-opening(60*d-24,d,True))*U
        # Contracted accesses counted by enumerating horizontal and diagonal endpoints.
        def merged(y):return min(y,d)
        if d in (481,721):
            L=Counter(merged(y) for y in range(1,d+2))
            R=L.copy()
            DL=Counter(merged(y+1) for y in range(1,d+1))
            DR=Counter(merged(y) for y in range(1,d+1))
            assert all(L[y]==R[y]==1+(y==d) and DL[y]==(y>1)+(y==d) and DR[y]==1 for y in range(1,d+1))
        s=(T-b)/(1-b)
        r=min(e/(1-U*(1-s)**2),rf/(1-U**2*(1-s)))
        l=min(e/(1-U),lf/(1-U*(1-T)))
        bound=F('.903') if d<721 else F('.904')
        assert r>bound and l>(F('.951') if d<721 else F('.952'))
        discard=(F('.2576259') if d<721 else F('.430304'))
        assert (F('.3') if d<721 else F('.5'))*l*r>discard
        for q,target in [(F('.9'),F('.045') if d<721 else F('.102')),(F(1),F('.069') if d<721 else F('.122'))]:
            assert q*(1-2*target)**2>1-discard
        if d==481:
            au,bu,cu=[opening(k,d,True) for k in (60*d-24,54*d+22,16*d-16)]
            assert cu<Z and 1-(1-au)*(1-bu)<2*T-T*T
    return dict(tv_squared_ceiling_e12=cut(tv,10**12)+1,minimum_triangle_slack_down_e12=cut(min_pair,10**12),
                dual_masks=[dual(d) for d in range(1,5)],
                edge_partitions=[boundary(n,d) for d in (481,721) for n in range(2,9)])
