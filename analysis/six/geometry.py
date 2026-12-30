"""Local checks for the first and last time rows, all d modulo 48 and both layer parities."""
from collections import defaultdict
def check(d,g):
    n=(d+1)//2;h=(d-1)//g;m=(n+g-1)//g;left=(d-1)-g*h
    assert m==(d-1)//(2*g)+1
    assert 0<=left<g and n>=2*g
    def G(i,l):return ((l-i%2)//2)*g//n
    assert not any(G(i,l) for i in [1,2] for l in range(1,h+1))
    assert sum(k*g//n==0 for k in range(n))==m
    # Column law of S3. Use T=4 to separate the three types of time rows.
    # Only the terminal cuts and two interior parities are needed.
    acc=defaultdict(int);mixed=defaultdict(list)
    rows=[1,2,3,4,h+1]
    for r in rows:
        for l in range(1,d+1):
            o=(r+l)%2;I=int(r>1);u=int(l>1);v=int(l<d)
            A,B,C,D=4+12*o*u,4+12*o*v,(1-o)*(8*I+4*u+4*v),8*o*I
            def add(t1,t2,K):
                if not K:return
                if r==1:acc[0,t2,G(1,l)]+=K
                elif r==h+1:acc[1,t1,G(h,l)]+=K
                elif G(r-1,l)!=G(r,l):
                    assert l%2==0
                    row[t1,t2]+=K
            row=defaultdict(int)
            for t in range(1,5):
                tt=min(4,t+1)
                add(t,t,20+30*(t==1 or t==4)+2*A)
                add(tt,tt,2*B)
                add(tt,t,2*C)
                add(t,tt,2*D)
            for (t1,t2),K in row.items():
                mixed[r-1,t1,G(r-1,l)].append((1,t2-t1,K))
                mixed[r,t2,G(r,l)].append((-1,t1-t2,K))
    for (i,t,a),edges in mixed.items():
        if i not in (2,3):continue
        for diagonal,pair in [(False, [82,58] if t==1 else [162,106] if t==4 else [84,36]),(True,[32,16])]:
            z=[(dx,K) for dx,dt,K in edges if bool(dt)==diagonal]
            assert len(z)==len(set(d for d,_ in z))<=2
            assert all(k<=v for k,v in zip(sorted([k for dx,k in z],reverse=True),pair))
    for (side,t,b),K in acc.items():
        assert K<=m*(160 if side==0 and t<4 else 320)
    return max(v/m for (i,t,b),v in acc.items() if not i and t<4), max(acc.values())/m
def verify():
    ds=list(range(481,529,2))+[719,721,723,769,911]
    L=[check(d,24) for d in ds]+[check(d,6) for d in (45001,75001)]
    return dict(cases=len(L),maxima=[max(i) for i in zip(*L)])
if __name__=='__main__':print(verify())