"""Scaling at fixed readout width. All bounds are checked with rational numbers.

The forward Pauli experiment, the geometric enumeration and Stim's detector
model are distinct constructions. Finite tests are checks on the proof, not
estimates of a threshold. Use reproduce.py --only scaling at the archive root.
"""
import argparse
from collections import Counter, defaultdict, deque
from fractions import Fraction as F
from math import log1p
from path_certificate import constants
import json
from pathlib import Path
import numpy as np
import stim

L=(-1,0,0)
R=(-2,0,0)

def circuit(d,T,p=.002):
    return stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,
        rounds=T,after_reset_flip_probability=p,before_measure_flip_probability=p,
        before_round_data_depolarization=p,after_clifford_depolarization=p).flattened()

def edge(support,mark):
    assert len(support)==2 and not mark or len(support)==1,(support,mark)
    if len(support)==1:
        return (L if mark else R,next(iter(support)))
    return tuple(sorted(support))

def inject(d,T):
    """Propagate one Pauli alternative per independent simulator instance."""
    c=circuit(d,T)
    labels={'X_ERROR':0,'DEPOLARIZE1':1,'DEPOLARIZE2':2}
    indices=[(i,labels[op.name],op.targets_copy()) for i,op in enumerate(c) if op.name in labels]
    n=sum(len(q)*(1,3,15)[k]//max(k,1) for i,k,q in indices)
    fs=stim.FlipSimulator(batch_size=n,num_qubits=c.num_qubits,disable_stabilizer_randomization=True)
    kinds=np.zeros(n,dtype=np.uint8)
    readout={}
    z=0
    coords=c.get_final_qubit_coordinates()
    for i,op in enumerate(c):
        if op.name not in labels:
            fs.do(op)
            continue
        k=labels[op.name]
        size=max(k,1)
        qs=[u.value for u in op.targets_copy()]
        for start in range(0,len(qs),size):
            for err in (range(1,4**size) if k else [1]):
                for off in range(size):
                    pauli=(err>>(2*off))&3
                    if pauli:
                        fs.set_pauli_flip(pauli,qubit_index=qs[start+off],instance_index=z)
                kinds[z]=k
                if i==indices[-1][0]:
                    x,y=map(int,coords[qs[start]])
                    readout[(y+1)//2,(x+1)//2]=z
                z+=1
    assert z==n and len(readout)==d*d
    mask=defaultdict(set)
    co=c.get_detector_coordinates()
    for i,(x,y,t) in co.items():
        x,y,t=map(int,(x,y,t))
        if (x+y)%4==0:
            v=(min(t+1,T),y//2,x//4)
            for s in np.flatnonzero(fs.get_detector_flips(detector_index=i)):
                mask[int(s)].symmetric_difference_update([v])
    obs=set(np.flatnonzero(fs.get_observable_flips(observable_index=0)).tolist())
    g=defaultdict(lambda:[0,0,0])
    for i in set(mask)|obs:
        pts=mask[i]
        if not pts and i not in obs:continue
        u,v=edge(pts,i in obs)
        if u==L:assert v[1]==1
        elif u==R:assert v[1]==d-1
        else:assert all(abs(x-y)<=1 for x,y in zip(u,v))
        g[u,v][kinds[i]]+=1
    raw={e:tuple(row) for e,row in g.items()}
    for j in range(1,d):
        for k in range((d+1)//2-1):
            assert ((T,j,k),(T,j,k+1)) in raw
    for (r,col),i in readout.items():
        assert (i in obs)==(r==1)
        assert mask[i]=={(T,j,(col-((col+j)%2))//2) for j in (r-1,r) if 1<=j<d}
    return raw,n

def fold(raw,d,g,h=None):
    n=(d+1)//2
    if h is None:
        h=(d-1)//g
    assert 1<=h<d and 1<=g<=n
    def map_v(v):
        if v==L:return L
        if v==R or v[1]>h:return R
        t,j,k=v
        return t,j,k*g//n
    tmp=defaultdict(lambda:[0,0,0])
    for (u,v),abc in raw.items():
        u,v=map_v(u),map_v(v)
        if u==v:continue
        assert {u,v}!={L,R}
        row=tmp[tuple(sorted([u,v]))]
        for j in range(3):row[j]+=abc[j]
    return {e:tuple(w) for e,w in tmp.items()}

def distance(graph):
    adj=defaultdict(list)
    for u,v in graph:
        adj[u].append(v);adj[v].append(u)
    dist={L:0}
    Q=deque([L])
    while Q:
        u=Q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v]=dist[u]+1
                Q.append(v)
    return dist[R]

def classify(u,v,d,T):
    assert u not in (L,R)
    t,r,k=u
    s,j,l=v
    if j==r:
        return 'V' if t!=s else 'J'
    if t==s:
        return 'S1' if T==1 else 'Si' if t==1 else 'Sf' if t==T else 'S'
    return 'D-' if r>j else 'D+'

def mass15(row):
    a,b,c=row
    return 30*a+10*b+2*c



def geom(d,T):
    """Generate elementary signatures column by column, before aggregation."""
    g=defaultdict(lambda:[0,0,0])
    def inc(u,v,a=0,b=0,c=0):
        if u==v:return
        w=g[tuple(sorted([u,v]))]
        w[0]+=a;w[1]+=b;w[2]+=c
    n=(d+1)//2
    for t in range(1,T+1):
        s=min(t+1,T)
        for r in range(1,d+1):
            for col in range(1,d+1):
                def vertex(j,t):
                    if j==0:return L
                    if j==d:return R
                    return (t,j,(col-j%2)//2)
                lo=vertex(r-1,t);hi=vertex(r,t)
                laterlo=vertex(r-1,s);laterhi=vertex(r,s)
                odd=(r+col)%2
                inc(lo,hi,int(t==1)+int(t==T),2,4+12*odd*(col>1))
                inc(laterlo,laterhi,c=4+12*odd*(col<d))
                if 1<r<d:
                    inc(hi,laterlo,c=(1-odd)*(8+4*(col>1)+4*(col<d)))
                    inc(lo,laterhi,c=8*odd)
                else:
                    inc(hi,laterlo,c=(1-odd)*(4*(col>1)+4*(col<d)))
        for j in range(1,d):
            for k in range(n):
                i=2*k+j%2
                inc((t,j,k),(s,j,k),a=2,c=8*(1+(0<i<d)))
                if k>0:
                    inc((t,j,k),(s,j,k-1),c=8)
    return {e:tuple(v) for e,v in g.items() if sum(v)}

def compare(d,T):
    raw,count=inject(d,T)
    proposed=geom(d,T)
    if raw!=proposed:
        keys=raw.keys()|proposed.keys()
        failures=[(x,raw.get(x),proposed.get(x)) for x in keys if raw.get(x)!=proposed.get(x)]
        raise AssertionError((d,T,len(failures),sorted(failures)[:8]))
    return len(raw),count

def dem_check(d,T,p):
    """Compare with the undecomposed detector model in double precision."""
    c=circuit(d,T,p)
    co=c.get_detector_coordinates()
    observed=defaultdict(float)
    for e in c.detector_error_model(decompose_errors=False).flattened():
        if e.type!='error':continue
        support=set();mark=0
        for node in e.targets_copy():
            if node.is_logical_observable_id():
                assert node.val==0
                mark^=1
            else:
                x,y,t=map(int,co[node.val])
                if (x+y)%4==0:
                    support.symmetric_difference_update([(min(T,t+1),y//2,x//4)])
        if not support and not mark:continue
        observed[edge(support,mark)]-=log1p(-2*e.args_copy()[0])
    raw=geom(d,T)
    assert observed.keys()==raw.keys()
    dif=max(abs(observed[e]+a*log1p(-2*p)+b*log1p(-4*p/3)/2+c*log1p(-16*p/15)/8)
            for e,(a,b,c) in raw.items())
    assert dif<1e-12
    return [d,T,p,len(raw),dif]


def check_counts(gph,d,T,g):
    n=(d+1)//2
    m=(n+g-1)//g
    h=(d-1)//g
    assert distance(gph)==h+1
    kappa=dict(S=60,Si=70,Sf=134,S1=144,V=54,J=0)
    kappa.update({'D-':16,'D+':8})
    bounds=dict(S=84,Si=82,Sf=162,S1=180,V=16,J=16)
    bounds.update({'D-':32,'D+':16})
    per_v=defaultdict(Counter)
    for (u,v),row in gph.items():
        if u==L:
            assert v[1]==1
            continue
        if u==R:
            assert v[1]==h
            continue
        typ=classify(u,v,d,T)
        mixed=u[2]!=v[2]
        if not mixed and T>1:
            dx,dt = v[1]-u[1],v[0]-u[0]
            assert (dx,dt)!=(0,0) and max(abs(dx),abs(dt))==1
            cost_key = (134 if u[0] in (1,T) else 60) if not dt else (
                54 if not dx else 16 if dx*dt<0 else 8)
            assert kappa[typ]<=cost_key
        assert mass15(row)<=(bounds[typ] if mixed else 2*m*kappa[typ]),(d,T,g,u,v,row)
        for z in [u,v]:
            per_v[z][typ,mixed]+=1
    for (t,j,k),cnt in per_v.items():
        mixed_types = {typ:n for (typ,mixed),n in cnt.items() if mixed}
        assert sum(mixed_types.values())<=10
        assert sum(bounds[typ]*n for typ,n in mixed_types.items())<=484
        for (typ,mixed),nr in cnt.items():
            cap=2
            if typ in ('D-','D+','V') and t in (1,T):cap=1
            if typ=='J':assert t==T and mixed
            assert nr<=cap
    b=2*m-1
    for j in range(1,h+1):
        for col in range(1,b+1):assert ((col-j%2)//2)*g//n==0
    if g==1:
        assert len(gph)==d*T+(3*d-5)*(T-1)
        for (u,v),(a,b,c) in gph.items():
            t,j,k=v
            if u in (L,R) or u[0]==t:
                r=(1 if u==L else d if u==R else j)
                leading=10*d-6+(4*d-4)*(r==1)
                trailing=10*d-6+(4*d-4)*(r==d)
                expected=(d*((t==1)+(t==T)),2*d,leading+trailing*(t>1)+(trailing+(12*d-4)*(1<r<d))*(t==T))
                if T==1:kap=128 if u in (L,R) else 144
                elif t==1:kap=78 if u==L else 70
                elif t==T:kap=118 if u==L else (126 if u==R else 134)
                else:kap=68 if u in (L,R) else 60
            else:
                inc=v[1]-u[1]
                if not inc:expected=(d+1,0,12*d-4);kap=54
                elif inc==1:expected=(0,0,4*d+4*(-1)**v[1]);kap=8
                else:expected=(0,0,8*d-4-4*(-1)**u[1]);kap=16
            assert (a,b,c)==expected
            assert (d-1)*kap<=mass15((a,b,c))<=(d+1)*kap
        if T==d:
            incident=Counter()
            for (u,v),abc in gph.items():
                for vertex in (u,v):
                    if vertex not in (L,R):
                        incident[vertex]+=mass15(abc)
            for (t,_,_),total in incident.items():
                cap=234 if t==1 else 346 if t==T else 292
                assert total<=cap*d
    return len(gph)


def check_zero_bands(vertices, odds, masses, den):
    # On the small whole-layer graphs compare two independent sums:
    # exact accepted masses, and the weight of simple paths out of the band.
    m=len(vertices)
    left=m
    for w in range(1,1+max(layer for _,layer,_ in vertices)):
        band={i for i,(_,layer,_) in enumerate(vertices) if layer<=w}
        mask=sum(1<<i for i in band)
        correct,wrong=[sum(masses[y+(bit<<m)] for y in range(1<<m) if not (y & mask))
                       for bit in (0,1)]
        assert (correct+wrong)*(1<<len(band))>=den
        def paths(v,seen):
            total=F(0)
            for j,u in odds[v]:
                if j in seen:
                    continue
                # First exit to an ignored vertex ends the path.
                total+=u*(paths(j,seen|{j}) if j in band else 1)
            return total
        bound=paths(left,{left})
        assert wrong<=correct*bound
        gamma=max(sum(u for _,u in odds[i]) for i in band)
        if gamma<1:
            assert bound<=len(odds[left])*gamma**w/(1-gamma)


def indexed(graph):
    verts=sorted(set().union(*(set(e) for e in graph))-{L,R})
    m=len(verts)
    nodes={v:j for j,v in enumerate(verts+[L,R])}
    indexed_edges=[(nodes[u],nodes[v],row) for (u,v),row in sorted(graph.items())]
    return verts,indexed_edges

def bec_check(gph,N,whole=False):
    """Exact enumeration of syndrome classes and connectivity partitions."""
    vertices,es=indexed(gph)
    m=len(vertices)
    odds=defaultdict(list)
    z=F(N-1,N)
    p=F(15,16)*(1-z*z)
    states=1<<(m+1)
    masses=[1]+[0]*(states-1)
    denominator=1
    partitions={tuple(range(m+2)):1}
    denom=1
    for i,j,(a,b,c) in es:
        assert b%2==0 and c%4==0
        rho=(1-2*p)**a*(1-4*p/3)**(b//2)*z**(c//4)
        s,t=rho.numerator,rho.denominator
        if whole:
            u=F(t-s,t+s)
            odds[i].append((j,u))
            odds[j].append((i,u))
        h=((1<<i)^(1<<j))%(states)
        masses=[masses[y]*(t+s)+masses[y^h]*(t-s) for y in range(states)]
        denominator*=2*t
        z2=defaultdict(int)
        for state,mass in partitions.items():
            merged=tuple(state[i] if x==state[j] else x for x in state)
            z2[state]+=s*s*mass
            z2[merged]+=(t*t-s*s)*mass
        denom*=t*t
        partitions=z2
    assert sum(partitions.values())==denom and sum(masses)==denominator
    if whole:
        check_zero_bands(vertices,odds,masses,denominator)
    disconnected=F(sum(k for s,k in partitions.items() if s[m]!=s[m+1]),denom)
    pairs=[(a+b,abs(a-b)) for a,b in zip(masses[:1<<m],masses[1<<m:])]
    second=sum(F(d*d,w) for w,d in pairs if w)/denominator
    zero2=F(pairs[0][1],pairs[0][0])**2
    assert 0<=second<=disconnected<=1
    by_risk=sorted([(F(d,w),w,d) for w,d in pairs if w],reverse=True)
    prefix=bias=0
    for _,w,d in by_risk:
        prefix+=w
        bias+=d
        # q(1-2R*)^2 <= D at every vertex of the retention curve.
        assert bias*bias<=disconnected*denominator*prefix
    absbias=F(bias,denominator)
    return dict(N=N,p=float(p),messages=1<<m,edges=len(es),
        m2=float(second),D=float(disconnected),peak2=float(by_risk[0][0]**2),zero2=float(zero2),qzero=float(F(pairs[0][0],denominator)),
        absbias=float(absbias),pointwise_violation=bool(by_risk[0][0]**2>disconnected),
        linear_violation=bool(absbias>disconnected))

def dual_check(width,height):
    """Enumerate every interior coloring with opposite colors on the vertical sides."""
    sides=defaultdict(list)
    for t in range(height-1):
        for i in range(width-1):
            a=(i,t);b=(i+1,t);c=(i,t+1);d=(i+1,t+1)
            for sign,tri in enumerate([(a,b,c),(d,b,c)]):
                for x,y in zip(tri,tri[1:]+tri[:1]):
                    sides[tuple(sorted([x,y]))].append((i,t,sign))
    tests=1<<((width-2)*height)
    for z in range(tests):
        def color(pt):
            x,y=pt
            if x==0:return 1
            if x==width-1:return 0
            return (z>>((x-1)*height+y))&1
        inside=defaultdict(list)
        for (a,b),nodes in sides.items():
            if color(a)==color(b):continue
            x=nodes[0]
            y=nodes[1] if len(nodes)>1 else a[1]
            inside[x].append(y)
            inside[y].append(x)
        assert all(len(nei)==2 for x,nei in inside.items() if not isinstance(x,int))
        assert len(inside[0])%2==1 and len(inside[height-1])%2==1
        reach={0}
        q=[0]
        for x in q:
            for v in inside[x]:
                if v not in reach:
                    q.append(v)
                    reach.add(v)
        assert height-1 in reach
    return tests

def run():
    assert __debug__,"Do not disable assertions"
    sizes=sorted(set((d,T) for d in (3,5,7,9,11,13) for T in (1,2,3,4,d))|
                 {(15,3),(17,4),(21,3),(25,3),(31,3)})
    injected=[]
    for d,T in sizes:
        n,e=compare(d,T)
        injected.append([d,T,n,e])
    print('Circuits, total distinct signatures and alternatives',
          len(injected),sum(i[2] for i in injected),sum(i[3] for i in injected),flush=True)
    grouped=[]
    for d,T in sorted(set(sizes)|{(25,25),(31,31),(61,4),(91,4),(121,4),(151,4)}):
        raw=geom(d,T)
        for g in range(1,(d+3)//2) if d<=31 else [1,2,3,6,15]:
            grouped.append([d,T,g,check_counts(fold(raw,d,g),d,T,g)])
    assert any(d==T==13 and g==6 for d,T,g,_ in grouped)
    assert any(d==T==25 and g==6 for d,T,g,_ in grouped)
    print('Grouped graphs and edge count',len(grouped),sum(i[-1] for i in grouped),flush=True)
    dem=[dem_check(d,t,p) for d in (3,5,9) for t in (1,2,d) for p in (.002,.0763/(d+1))]
    print("Detector models",len(dem),sum(i[3] for i in dem),max(i[-1] for i in dem),flush=True)
    tests=[]
    for d,T in [(3,1),(3,2),(3,3),(5,1),(7,1)]:
        for g in range(1,(d+3)//2):
            for N in (32,256,2048):
                r=bec_check(fold(geom(d,T),d,g),N,whole=(g==1))
                tests.append(dict(d=d,T=T,g=g,**r))
    print('Exact erasure comparisons',len(tests),'and messages',sum(t['messages'] for t in tests),flush=True)
    dual=[[m,n,dual_check(m,n)] for m,n in [(3,3),(4,4),(5,5),(6,3),(3,6)]]
    print('Interfaces',sum(i[2] for i in dual),flush=True)
    return dict(stim=stim.__version__,numpy=np.__version__,constants=constants(),
                forward_d_T_edges_trials=injected,groups_d_T_g_edges=grouped,
                dem=dem,erasure=tests,dual_width_height_count=dual)


def verify():
    got=run()
    expected=json.loads(Path(__file__).with_name("scaling.json").read_bytes())
    # Ignore platform rounding in the DEM residual only. dem_check asserts its bound.
    for data in (got,expected):
        assert all(0 <= x[-1] < 1e-12 for x in data["dem"])
        data["dem"]=[x[:-1] for x in data["dem"]]
    assert got==expected
    # Test the thresholds actually used in the Letter and Supplement.
    folder=Path(__file__).resolve().parents[1]
    letter=(folder/"prl_main.tex").read_text("utf8")
    si=(folder/"prl_supplement.tex").read_text("utf8")
    for text in (letter,si):
        for token in ("0.001","0.013","0.0763","0.078",r"p(d+1)",r"2gj+1",
                      r"g\ge6",r"0.0763\le x\le 0.013g","tomarOptimal"):
            assert token in text, token
        for obsolete in ("0.0052g",r"g\ge15","0.077", "0.0009816234874304"):
            assert obsolete not in text, obsolete
    c=got["constants"]
    for count in [c["states"],c["transitions"],c["extra_wall_rows"]]:
        assert format(count,",") in si
    for name in ("warm","cold"):
        assert "0."+str(c[name]["ceil_1e10"]) in si
    for token in ("0.00051767","0.45","1.07289","6001",r"114/125",r"41/50"):
        assert token in si,token
    # S3: at most two spatial edges, with one or two time directions.
    # Check both coefficients of each affine upper envelope a*d+b.
    for spatial, directions, cap in [((78,-20),1,234),((68,-32),2,292),((134,-44),1,346)]:
        a,b=spatial
        assert 2*a+directions*(54+16+8)==cap
        assert 2*b+directions*(22+8)<=0
    xmax=F(c["scaled_window_g6"][1])
    assert 346*xmax/30==F(2249,2500)<F(9,10) and 2*xmax<1
    for token in (r"234d,292d,346d",r"346 d x",r"2^{-dw}",r"10d(0.9)^w",r"\log(10/9)"):
        assert token in si,token
    assert r"q_P^*(r)" in letter and r"\(M_g\) meets the target at full retention" in letter
    print("Verified circuit signatures, path and erasure bounds, and fixed-error retention.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",type=Path,help="Write a new result to a separate file.")
    args=parser.parse_args()
    if args.write:
        with args.write.open('x',encoding='utf8',newline='\n') as out:
            out.write(json.dumps(run(),indent=2,sort_keys=True)+'\n')
    else:
        verify()
