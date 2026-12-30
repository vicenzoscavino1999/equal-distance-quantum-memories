"""Independent checks of edge laws, interface counts and finite triangular crossings."""
from intermediate import *
from collections import defaultdict
mix_sets=((36,84,16,16,32,16),(106,162,16,16,16,32,16),(58,82,16,32,16))

def wiring():
    # All layer parities and time types. Both interfaces and both end groups.
    nedge=0
    for d in range(13,122,12):
        graph=sc.geom(d,3)
        for g in [1,6]:
            E=sc.fold(graph,d,g)
            nedge+=sc.check_counts(E,d,3,g)
            m=defaultdict(list)
            for (u,v),r in E.items():
                K=sc.mass15(r)
                if u in (L,R):
                    if g==1:assert K>=68*d-32
                elif g==1:
                    key=sc.classify(u,v,d,3)
                    assert K>=dict(Si=60*d-24,Sf=60*d-24,S=60*d-24,V=54*d+22,**{'D-':16*d-16,'D+':8*d-8})[key]
                elif u[2]!=v[2]:
                    for z in [u,v]:m[z].append(K)
            for (time,layer,k),values in m.items():
                allowed=list(mix_sets[2 if time==1 else 1 if time==3 else 0])
                for w in values:allowed.remove(w)
            if g==6:
                acc=[]
                for (u,v),abc in E.items():
                    if v[0]==3 and v[2]==0 and (u in (L,R) or (u[0]==3 and u[2]==0)):
                        acc.append(sc.mass15(abc))
                assert len(acc)==(d-1)//6+1 and min(acc)>=236*((d-1)//12)+82
            if d in (13,25,37):
                raw=sc.fold(sc.geom(d,d),d,g)
                def index(u):
                    if u==L:return d*(d-1)
                    if u==R:return d*(d-1)+1
                    t,j,k=u
                    return (t-1)*(d-1)+(j-1)*g+k
                assert build(d,g)=={tuple(sorted((index(u),index(v)))):abc for (u,v),abc in raw.items()}
    print('Projected edges at three times checked:',nedge)
    for d in (13,25,37,49):
        print('Stim, complete signature comparison',sc.dem_check(d,3,.078/(d+1)))

def square_probability(n):
    # Independent frontier sum for a finite square. The left side has label 0.
    # The other frontier labels distinguish connected components, normalized by first visit.
    t=F(43956,100000)
    z=(1-2*t)/(1-t*t)
    states={(0,)*(n+1):F(1)}
    def merge(v,i,j):
        lo,hi=sorted((v[i],v[j]))
        return tuple(lo if u==hi else u for u in v)
    def canonical(v):
        d={0:0}
        return tuple(d.setdefault(u,len(d)) for u in v)
    for x in range(1,n+1):
        tmp={a+tuple(range(n+2,2*n+3)):p for a,p in states.items()}
        for y in range(n+1):
            edges=[(y,y+n+1,t)]
            if y<n: edges+=[(y+1,y+n+1,z),(y+n+1,y+n+2,t)]
            for i,j,p in edges:
                nxt=defaultdict(F)
                for s,w in tmp.items():
                    nxt[s]+=w*(1-p)
                    nxt[merge(s,i,j)]+=w*p
                tmp=nxt
        states=defaultdict(F)
        for a,p in tmp.items():states[canonical(a[n+1:])]+=p
        assert sum(states.values())==1
    return sum(p for a,p in states.items() if 0 in a)

if __name__=='__main__':
    wiring()
    for n in range(1,5):
        p=square_probability(n)
        print('critical square',n,float(p))
        assert p>F(1,2)
