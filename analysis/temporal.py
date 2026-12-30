"""Changing the final parity map (Secs. S2-S4).
Check the open time boundary, transfer bounds and the fixed-width example.
Run from the archive root via python -B reproduce.py --only temporal.
"""
import argparse
from pathlib import Path
import itertools, hashlib
from functools import lru_cache
import numpy as np
import pymatching
import scaling as geo
from collections import Counter,defaultdict
from fractions import Fraction as F

from math import log1p,log,comb,factorial
import math,time
import stim

ROOT=Path(__file__).resolve().parents[1]

def xor(a):
    x=0
    for v in a:x^=v
    return x

def ones(m):
    while m:
        b=m&-m
        yield b.bit_length()-1
        m^=b

def interval(a,b):
    return ((1<<a)-1)^((1<<b)-1)

def instrument(d,T,g,h,p):
    c=stim.Circuit.generated("surface_code:rotated_memory_z",distance=d,rounds=T,
       after_clifford_depolarization=p,after_reset_flip_probability=p,
       before_measure_flip_probability=p,before_round_data_depolarization=p).flattened()
    n=(d+1)//2
    assert h>=2 and h<d and 1<=g<=n and T>=2
    # packed bits: grouped differences, then whole closure differences, then d row parities
    end=(T-1)*g*h
    off=end+h
    def project(x,y,t):
        i=y//2-1
        if (x+y)%4 or i>=h:return 0
        assert 0<=i<h
        if t>=T-1:return 1<<(end+i)
        return 1<<((t*h+i)*g+g*(x//4)//n)
    coords={i:tuple(map(int,xy)) for i,xy in c.get_final_qubit_coordinates().items()}
    dmap={i:tuple(map(int,v)) for i,v in c.get_detector_coordinates().items()}
    end_data=[q.value for op in c if op.name=='M' for q in op.targets_copy()]
    label=next(op for op in c if op.name=='OBSERVABLE_INCLUDE')
    assert {end_data[a.value] for a in label.targets_copy()}=={a for a in end_data if coords[a][1]==1}
    X=[0]*c.num_qubits;Z=[0]*c.num_qubits
    t=T
    raw=defaultdict(lambda:[0,0,0])
    count=0
    for op in reversed(list(c)):
        tag=op.name
        if tag in ('TICK','QUBIT_COORDS','OBSERVABLE_INCLUDE','DETECTOR'):continue
        qs=[a.value for a in op.targets_copy()]
        if tag=='M':
            for q in qs:
                row=(coords[q][1]-1)//2
                # Last check parity is XOR of consecutive rows.
                X[q]=(1<<(off+row))^sum(1<<(end+j) for j in [row-1,row] if 0<=j<h)
                Z[q]=0
        elif tag=='MR':
            t-=1
            for q in qs:
                x,y=coords[q]
                # Ignore the omitted last ancilla outcome.
                X[q]=project(x,y,t)^project(x,y,t+1) if t<T-1 else 0
                Z[q]=0
        elif tag=='R':
            for q in qs:X[q]=Z[q]=0
        elif tag=='H':
            for q in qs:X[q],Z[q]=Z[q],X[q]
        elif tag=='CX':
            for a,b in zip(qs[::2],qs[1::2]):
                X[a]^=X[b];Z[b]^=Z[a]
        elif tag in ('X_ERROR','DEPOLARIZE1','DEPOLARIZE2'):
            k={'X_ERROR':0,'DEPOLARIZE1':1,'DEPOLARIZE2':2}[tag]
            for a in range(0,len(qs),max(1,k)):
                q=qs[a]
                sigs=[0,X[q]]
                if k:
                    sigs+=[z^Z[q] for z in sigs]
                    if k==2:
                        v=qs[a+1]
                        sigs+=[z^X[v] for z in sigs]
                        sigs+=[z^Z[v] for z in sigs]
                count+=len(sigs)-1
                for s in sigs[1:]:
                    if s:raw[s][k]+=1
        else:raise AssertionError(tag)
    assert t==0
    # Independent verification using the complete detector model and raw final mark.
    # Recover all d cut bits by prefix addition of the whole-layer differences.
    chk=defaultdict(float)
    for err in c.detector_error_model(decompose_errors=False).flattened():
        if err.type!='error':continue
        b=v=m=0
        for a in err.targets_copy():
            if a.is_logical_observable_id():
                m^=1
            elif a.is_relative_detector_id():
                x,y,t=dmap[a.val]
                if (x+y)%4:continue
                v^=project(x,y,t)
                b^=1<<(y//2)
        b^=m
        sh=1
        while sh<d:b^=b<<sh;sh*=2
        z=v|((b&((1<<d)-1))<<off)
        if z:chk[z]+=log1p(-2*err.args_copy()[0])
    assert raw.keys()==chk.keys()
    delta=max(abs(chk[z]-(a*log1p(-2*p)+b*log1p(-4*p/3)/2+c*log1p(-16*p/15)/8))
              for z,(a,b,c) in raw.items())
    assert delta<1.e-10
    return raw,count,delta

def split(d,T,g,h,raw):
    H=h+1
    B=h*g; top=(T-1)*B; off=top+h
    mm=((d+1)//2+g-1)//g
    def pos(code):
        if code>=top:return T,code-top+1,-1
        return 1+code//B,1+(code%B)//g,code%g
    obs=lambda j:1<<j if 0<=j<top else 0
    dep=lambda j:pos(j)[1] if j>=0 else (0 if j==-1 else H if j==-2 else pos(-3-j)[1])
    G=defaultdict(int)
    last=[0]*H
    assoc=defaultdict(lambda:Counter())
    witnesses=Counter()
    for mask,(a,b,c) in raw.items():
        K=30*a+10*b+2*c
        full=mask>>off
        assert full.bit_count()<=1
        true=full&((1<<H)-1)
        visible=mask&((1<<off)-1)
        old=visible&((1<<top)-1)
        if not visible:
            assert not true
            continue
        ends=list(ones(visible))
        assert 1<=len(ends)<=2
        if len(ends)==1:ends.insert(0,-1 if true&1 else -2)
        u,v=ends
        i,j=dep(u),dep(v)
        assert interval(i,j)==true and abs(i-j)<=1
        original=true
        if v>=top:
            # Includes the closure incident to a physical side.
            if true:last[min(i,j)]+=K
            if 0<=u<top:
                assert pos(u)[0]==T-1
                assoc[u][j-i]+=K
                if true:witnesses['diagonal port']+=1
                v=-3-u   # one free end per measured vertex
                assert dep(v)==dep(u)
            else:
                assert not old
                continue
        else:
            original=0
            if u<0 and pos(v)[0]==T-1:witnesses['side at penultimate']+=1
        assert obs(u)^obs(v)==old
        assert true==interval(dep(u),dep(v))^original
        G[tuple(sorted((u,v)))]+=K
    cross=Counter()
    maxima=Counter()
    for (u,v),K in G.items():
        if u in (-1,-2):continue
        if u<0:
            name='port'
            assert K<=156*mm and K==sum(assoc[v].values())
            assert v>=top-B
        else:
            a,i,b=pos(u);t,j,e=pos(v)
            name={(0,1):'F' if a==1 else 'S',(1,0):'V',(1,-1):'D-',(1,1):'D+'}[t-a,j-i]
            if b!=e:
                assert K<=84 and abs(e-b)==1
                cross[u,t-a,j-i]+=1
                cross[v,a-t,i-j]+=1
                name='jump'
            else:
                assert K<=mm*dict(zip(('F','S','V','D-','D+'),(140,120,108,32,16)))[name]
        maxima[name]=max(maxima[name],K)
    assert max(cross.values(),default=0)<=1
    assert len(assoc)==B and max(last)<=158*d+16
    assert len([u for u,v in G if u<-2])==B
    return list(G),[dep(u) for u in range(top)],max(last),maxima,witnesses,assoc

def physical():
    total=0
    for d,T,g,h in [(3,3,1,2),(5,3,2,2),(7,4,3,2),(13,5,3,4),
                    (25,25,3,8),(49,5,24,2),(51,4,25,2),(97,4,24,4)]:
        groups,number,err=instrument(d,T,g,h,.002 if d==25 else .078/(d+1))
        G,depth,last,cap,wit,assoc=split(d,T,g,h,groups)
        total+=number
        print('circuit',d,T,g,h,'alts',number,'signatures',len(groups),'log err',format(err,'.2g'),
              'open edges',len(G),'last K',last,'max port',cap['port'],'jump',cap['jump'],dict(wit),flush=True)
        if d==25:
            print('example port',next((i,j) for i,j in assoc.items() if len(j)==3))
    assert total==5174135
    print('physical alternatives checked',total,flush=True)


def reduce_edge(mask,d,T,g,h,G):
    top=(T-1)*g*h
    z=mask>>(top+h)
    known=mask&((1<<top)-1)
    tail=(mask>>top)&((1<<h)-1)
    cut=z&((1<<(h+1))-1)
    if tail:
        if not known:return cut<<len(G)
        child,=ones(known)
        return (1<<G.index((-3-child,child)))|(cut<<len(G))
    if not known:return 0
    observed=tuple(ones(known))
    if len(observed)==1:observed=(-1 if z&1 else -2,)+observed
    return 1<<G.index(observed)

def conv(raw,keys,L,p):
    # Exact characteristic products from the physical sites. Unnormalized integer masses.
    vec=np.zeros((1<<L,3),dtype=np.int64)
    for mask,(a,b,c) in raw.items():vec[keys[mask]]+=[a,b,c]
    def had(w):
        n=1
        while n<len(w):
            tmp=w.reshape(-1,2*n,w.shape[1])
            x=tmp[:,:n].copy();y=tmp[:,n:].copy()
            tmp[:,:n]=x+y;tmp[:,n:]=x-y
            n*=2
    sums=vec.sum(axis=0)
    had(vec)
    k=sums-vec
    # The auxiliary open edges are NOT individually linear functions of the 
    # physical Pauli at each site. Half-integer exponents can occur here.
    denom=8 if np.any(k[:,2]%16) else 16
    assert np.all(k%[2,4,denom]==0)
    k//=[2,4,denom]
    base=1-16*p/15
    if denom==8:
        a=F(math.isqrt(base.numerator),math.isqrt(base.denominator))
        assert a*a==base
        base=a
    m=np.ones((len(k),1),dtype=object)
    for t,bias in enumerate([1-2*p,1-4*p/3,base]):
        high=int(k[:,t].max())
        table=np.array([bias.numerator**i*bias.denominator**(high-i) for i in range(high+1)],dtype=object)
        m[:,0]*=table[k[:,t]]
    had(m)
    assert min(m[:,0])>0
    return m[:,0]

def verify_product(mu):
    # Test 2x2 minors across all configurations, not only pairwise independence.
    for i in range(len(mu).bit_length()-1):
        rows=mu.reshape(-1,2,1<<i)
        assert np.array_equal(rows[:,1,:]*mu[0],rows[:,0,:]*mu[1<<i])

def exact_local(d,T,g,h):
    p=F(78,1000*(d+1)) if d==3 else F(15,16)*(1-F(144,145)**2)
    assert F(".0763")<=p*(d+1)<=F(".078")
    print("p",p,float(p))
    raw=instrument(d,T,g,h,float(p))[0]
    G,depth,*_=split(d,T,g,h,raw)
    M=len(G);H=h+1
    key={u:reduce_edge(u,d,T,g,h,G) for u in raw}
    law=conv(raw,key,M+H,p).reshape(1<<H,1<<M)
    mass=law.sum();E=law.sum(axis=0); Z=law.sum(axis=1)
    verify_product(E);verify_product(Z)
    # Compare the law obtained from the independent auxiliary variables with the
    # actual joint observation (prefix syndrome, b) through its linear characters.
    def measured(z):
        v=0
        for i in ones(z%len(E)):
            a,b=G[i]
            da=depth[a] if a>=0 else (0 if a==-1 else H if a==-2 else depth[-3-a])
            db=depth[b]
            v^=(1<<a if a>=0 else 0)^(1<<b)^(interval(da,db)<<len(depth))
        return v^((z>>M)<<len(depth))
    bare={a:(a%2**len(depth))|(((a>>(len(depth)+h))%(1<<H))<<len(depth)) for a in raw}
    assert all(measured(key[z])==v for z,v in bare.items())
    direct=conv(raw,bare,len(depth)+H,p)
    collapsed=np.zeros(len(direct),dtype=object)
    for u,value in enumerate(law.reshape(-1)):collapsed[measured(u)]+=value
    assert np.array_equal(collapsed*int(direct.sum()),direct*int(collapsed.sum()))
    # A mixed-time diagonal affects both a port and a closure row.
    x=next(i for i in key.values() if i>>M and i%len(E))
    port,row=x%len(E),x>>M
    zbit=np.flatnonzero(np.arange(len(Z))&row)
    ebit=np.flatnonzero(np.arange(len(E))&port)
    both=law[np.ix_(zbit,ebit)].sum()
    cov=F(both*mass-Z[zbit].sum()*E[ebit].sum(),mass**2)
    assert cov>0
    # Same open edge with and without the diagonal, plus one final-only edge.
    assert row==2 and all(m in key.values() for m in [x,port,1<<M])
    assert x^port^(1<<M)==3<<M
    # Controls with integer costs in log(2) units, allowing exact ties.
    cls=[(E[0]//E[1<<j]).bit_length()-1 for j in range(M)]
    assert min(cls)>0
    def dep(u):return depth[u] if u>=0 else 0 if u==-1 else H if u==-2 else depth[-3-u]
    sy=[sum(1<<u for u in e if u>=0) for e in G]
    cr=[interval(dep(i),dep(j)) for i,j in G]
    metrics=[]
    choices=defaultdict(list)
    low=defaultdict(lambda:10**9)
    for mask in range(1<<M):
        active=list(ones(mask))
        synd=xor(sy[i] for i in active)
        b=xor(cr[i] for i in active)
        cost=sum(cls[i] for i in active)
        metrics.append((synd,b,cost))
        if cost<low[synd]:low[synd]=cost;choices[synd]=[mask]
        elif cost==low[synd]:choices[synd].append(mask)
    tests=0;fails=0;indepfails=0
    for m,(s,y,cost) in enumerate(metrics):
        for f in choices[s]:
            v=m^f
            assert not metrics[v][0]
            delta=metrics[v][1]
            for final in range(1<<H):
                b=y^final
                pf=(b^(b>>1))&((1<<h)-1)
                z=0
                for i in range(h):
                    z|=(((z^pf)>>i)&1)<<(i+1)
                guess=(z^metrics[f][1]).bit_count()>H//2
                wrong=guess!=(b&1)
                tests+=1
                assert wrong==((delta^final).bit_count()>H//2)
                if wrong and f==choices[s][0]:
                    fails+=law[final,m];indepfails+=Z[final]*E[m]
    print('exact d,T, open bits, joint cells, ties included',d,T,M,law.size,tests,
          'Cov',float(cov),'R, fictitious R',fails/mass,indepfails/(mass*mass),flush=True)

def all_paths():
    # All simple leaf paths. Boundary vertices are individual leaves.
    raw=instrument(5,3,2,2,.013)[0]
    G,depth,*_=split(5,3,2,2,raw)
    H=3;M=len(G);n=len(depth)
    def dep(u):return depth[u] if u>=0 else 0 if u==-1 else H if u==-2 else depth[-3-u]
    sy=[sum(1<<u for u in e if u>=0) for e in G]
    cr=[interval(dep(u),dep(v)) for u,v in G]
    adj=defaultdict(list)
    for i,(u,v) in enumerate(G):
        if u>=0:adj[u].append((v,i))
        adj[v].append((u,i))
    paths=[]
    def expand(a,j,seen,bits,bt,sd):
        for y,i in adj[j]:
            if bits>>i&1:continue
            if y>=0 and seen>>y&1:continue
            B=bits|(1<<i)
            if y<0:
                if i>a:
                    assert (bt^cr[i])==interval(dep(G[a][0]),dep(y)) and sd==sy[i]
                    paths.append((B,G[a][0]<-2 and y<-2,bt^cr[i]))
            else:expand(a,y,seen|1<<y,B,bt^cr[i],sd^sy[i])
    for k,(u,v) in enumerate(G):
        if u<0:expand(k,v,1<<v,1<<k,cr[k],sy[k])
    assert len(set(i for i,_,_ in paths))==len(paths)
    # Min-cost correction by subset DP. Every syndrome/zero-syndrome path
    # pair is realizable by the true error f XOR path.
    bits=np.array([i for i,_,_ in paths],dtype=np.uint64)
    ids=1<<np.arange(M,dtype=np.uint64)
    incidence=((bits[:,None]&ids)!=0).astype(np.int64)
    sel=Counter()
    # All complete residual walks, including branches, obey the XOR interval identity
    # by linearity. Cost checks below also include paths sharing interior vertices.
    for vals in ([1]*M,[7+(i*23)%17 for i in range(M)],
                  [11 if u<-2 else 31 if (u>=0 and (u^v)&1) else 9 for u,v in G]):
        options={0:(0,0)}
        for i,e in enumerate(sy):
            for s,(cost,f) in list(options.items()):
                p=s^e
                options[p]=min(options.get(p,(10**7,0)),(cost+vals[i],f|1<<i))
        assert len(options)==1<<n
        for c,Fmask in options.values():
            gaps=incidence@np.array([a*(-1 if Fmask>>i&1 else 1) for i,a in enumerate(vals)])
            assert min(gaps)>=0
            sel['ties']+=int((gaps==0).sum())
            sel['tested']+=len(gaps)
    print('d=5 T=3',len(paths),'undirected simple leaf paths',sum(a for _,a,_ in paths),
          'between ports',dict(sel),flush=True)


def analytic():
    # j>=1250 gives d>=60001. No floating-point test in the finite certificate.
    j=1250;g=24;d=2*j*g+1
    x=F('0.078')
    u=list(map(F,['.183','.15625','.1407','.04175','.0209','.2035']))
    w=list(map(F,['.857','.791','.751','.409','.290','.903']))
    ceiling=[175,162,154,84,60]
    for i,K in enumerate([140,120,108,32,16,156]):
        assert x*(K*(j+1)+(64 if i==5 else 0))/(60*j)<u[i]
        assert 4*u[i]<w[i]**2
        if i<5:assert w[i]**2<24*F(ceiling[i],1000)**2
    assert 84*x/30==F('.2184')<1
    assert F('1.2184')**2<F('.005')**2*(d-1)
    assert (158*d+16)/(d+1-2*x)<158
    y=x*158/15
    assert (1-sum((-y)**a/factorial(a) for a in range(12)))/2<F('.281')
    # Two equal port costs. Worst cases on the three nonempty half-lines.
    b=u[-1]/24
    assert max(F(1,4),(2-b)/(4*(1-b)),1/(4*(1-b)**2)) < F('.503')
    assert w[-1]**2/2<F('.408')
    assert 3*F('.204')**2/24<F('.006')
    # For a same-group one-step bridge, max cost < sum of remaining two.
    assert (1-u[1]/24)*u[-1]**2 < (24-u[-1])**2*u[1]/24
    # A cross-group bridge at the same size admits a single dominant fault.
    column=2*(j+1)
    assert [g*((column-i%2)//2)//(g*j+1) for i in [3,4]]==[0,1]
    assert (d-1)>(1/b-1)**2 and max(u[:-1])<u[-1] and F(1,d)<b
    print('d=60001 costs',log(d-1),2*log(1/b-1),'different-group, single bad step')
    er=[]
    for rat in (F(8),F(36,5),F(32,15)):
        z=rat*F('0.0763')*10000/10002
        er.append((1-sum((-z)**m/factorial(m) for m in range(17)))*F(9999,10000))
    kappa=sum(er)-math.prod(er)-1
    assert kappa>F('0.00051767') and er[0]>F('.45')
    print('triangular sign',float(kappa),'access',float(er[0]))

# Ordered in reverse pairs. First coordinate = spatial step. Second = steps into the past.
MOVES=((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(-1,1),(1,-1))
def matrix(z):
    a=[175,175,154,154,84,84,60,60]
    q=[z**i for i,j in MOVES]
    A=[[F(0) if d==(b^1) else F(a[d],1000)*q[d] for d in range(8)]+[F(5,1000)*sum(q)] for b in range(9)]
    row=list(map(sum,A))
    r2=[sum(x*y for x,y in zip(r,row)) for r in A]
    return max(row),max(r/rr for r,rr in zip(r2,row))

def series():
    # State 8 = start or last move changed group. Exact integers, common scale 1000**k.
    K=80; alpha=F(27,25); w=[162,162,154,154,84,84,60,60]
    for z in [alpha,1/alpha,F(3,2),F(2,3)]:
        a,b=matrix(z)
        print('transfer',z,float(a),float(b))
        if z in (alpha,1/alpha):assert a<1 and b<F('.87')
        else:assert a<F('1.05') and b<F('.94')
    assert 1+F('1.05')/F('.06')<19
    width=2*K+3; zero=K+1
    v=np.zeros((9,K+2,width),dtype=object)
    v[8,0,zero]=1
    direct=first_terms()
    sums=F(0)
    adv=F('.503')*F('.408')
    for k in range(1,K+1):
        t=v.sum(axis=0)
        nxt=np.zeros_like(v)
        for i,(dx,dt) in enumerate(MOVES):
            # Only ordinary-ordinary reverse steps are forbidden.
            # Mixed moves remain possible immediately after inverse projected moves.
            a=slice(max(0,-dt),min(k,k-dt+1))
            b=slice(max(0,dt),k+dt)
            p=slice(zero-k+1,zero+k);q=slice(zero-k+1+dx,zero+k+dx)
            nxt[i,b,q]=(t[a,p]-v[i^1,a,p])*w[i]
            nxt[8,b,q]+=t[a,p]*5
        v=nxt
        weights=v[:,0,:].sum(axis=0)
        if k==1:
            assert weights[zero+1]==weights[zero-1]==167
            sums=(F('.006')+adv*F(10,1000))*(alpha-1)
        else:
            # Compute tilted weight, retaining displacement signs until the end.
            val=sum(int(weights[zero+x])*(27**abs(x)*25**(k-abs(x))-25**k)
                    for x in range(-k,k+1))
            if k<=6:assert val==direct[k]
            sums+=adv*F(val,25000**k)
        if k in (1,2,3,10,20,40,80):print('tilted sum <= length',k,float(sums))
    tail=adv*2*F('.87')**K/F('.13')
    lo=alpha-1-(alpha-1)**2/2
    print('tail upper',float(tail),'log lower',lo,'ratio upper',float((sums+tail)/lo))
    assert sums<F('.011891279') and tail<F('.0000458')
    assert (sums+tail)/lo<F('.155431')<F('.156')
    assert F('.156')<F('.171')
    assert (F('.171')-F('.156'))*lo==2*F('.024')**2==F('.001152')
    assert F('.171')+F('.305')+2*F('.0115')==F('.499')
    for j,targ in [(1250,'0.119'),(1500,'0.064'),(2000,'0.020'),(4000,'0.0002')]:
        g=24;H=2*j+1; d=g*(H-1)+1
        # Use sqrt(24)<4.9 and a strict lower Taylor bound for positive exp.
        main=2/sum((F('.001152')*H)**i/factorial(i) for i in range(41))
        side=2*F('.903')*F('4.9')*19*3*F(2,3)**(math.ceil(F('.0115')*H)-1)
        end=g*(d-1)*19*F(2,3)**(H-2)
        assert main+side+end<F(targ)
        print('g=24 j d',j,d,'bound',float(main+side+end),'side-to-port term',float(side))


def first_terms():
    # Scalar enumeration without arrays, for the first six return coefficients.
    aux=[0]*7
    def dfs(x,y,t,n,c):
        if y==0:
            aux[n]+=c*(27**abs(x)*25**(n-abs(x))-25**n)
        if n==6:return
        for a,(i,j) in enumerate(MOVES):
            if y+j<0: continue
            if (a^1)!=t:
                dfs(x+i,y+j,a,n+1,c*[162,162,154,154,84,84,60,60][a])
            dfs(x+i,y+j,8,n+1,c*5)
    dfs(0,0,8,0,1)
    return aux

def finite_reference():
    t=F('.43956');z=(1-2*t)/(1-t*t)
    u=(1-t)*(1-z)
    assert 2*t+z-t*t*z==1
    # The three leaf pairs and triple determine the star/triangle partition.
    for a,b,c in [(t,t,z),(t,z,t),(z,t,t)]:
        assert a+(1-a)*b*c==(1-b)*(1-c)
    assert t*t+2*t*z-2*t*t*z==(1-t)**2*(1-z)
    for d in (721,60001):
        def bond(K):
            v=F('0.1526')*K/(15*(d+1))
            return 1-sum((-v)**i/factorial(i) for i in range(23))
        a,b,c,f,e,L,R=[bond(k) for k in (60*d-24,54*d+22,16*d-16,8*d-8,68*d-32,118*d-44,126*d-52)]
        assert a>t and b<t and c>z and bond(74*d-20)>1-u
        assert min(a+(1-a)*b*f,b+(1-b)*a*f)>t
        assert a+b-a*b>2*t-t*t and a*b+(a+b-2*a*b)*f>t*t
        s=(t-b)/(1-b)
        le=min(1,e/(1-u),L/(1-u*(1-t)))
        ri=min(1,e/(1-u*(1-s)**2),R/(1-u*u*(1-s)))
        assert le>F('.952') and ri>F('.904')
        gap=1-le*ri/2
        assert gap<F('.569696') and gap<F('.9')*(1-2*F('.102'))**2 and gap<(1-2*F('.122'))**2
        print('lower crossing d, rate',d,float(le*ri/2))
    print('discard vs 0.02',float(1-F('.569696')/F('.96')**2))


# The last observation combines all groups at each of the first h layers.
D=1<<52
@lru_cache(None)
def rate(abc,p):
    a,b,c=abc
    r=(1-2*p)**(8*a)*(1-4*p/3)**(4*b)*(1-16*p/15)**c
    x=r*(D//2)**8
    k=math.isqrt(math.isqrt(math.isqrt(x.numerator//x.denominator)))
    k+=int(k**8<x)
    assert (k-1)**8<x<=k**8
    return D//2-k
def mixgraph(raw,d,T,ns):
    n=(d+1)//2
    assert sum(ns)==d-1
    o=list(itertools.accumulate([0]+ns))
    def loc(x):
        if x==geo.L:return -2
        if x==geo.R or x[1]>len(ns):return -1
        t,i,k=x
        if t==T:return (T-1)*o[-1]+i-1
        return (t-1)*o[-1]+o[i-1]+k*ns[i-1]//n
    G=defaultdict(lambda:[0]*3)
    for (u,v),abc in raw.items():
        a,b=sorted((loc(u),loc(v)))
        if a==b:continue
        assert b>=0
        w=G[a,b]
        for i,s in enumerate(abc):w[i]+=s
    return {e:tuple(w) for e,w in G.items()}
def matcher(G,p):
    M=pymatching.Matching()
    edges=sorted(G)
    left,right=np.asarray(edges).T
    rates=np.array([rate(G[e],p) for e in edges],dtype=np.uint64)
    for (i,j),a in zip(edges,rates):
        weight=math.log((D-int(a))/int(a))
        if i<0:M.add_boundary_edge(j,weight=weight,fault_ids={0} if i==-2 else set())
        else:M.add_edge(i,j,weight=weight)
    assert M.num_edges==len(G)
    return M,left,right,rates

# Sec. S4. Philox seed, group counts in layer order, edge and detector
# counts, matching failures and the first 16 hex digits of SHA-256 over
# consecutive (prediction, logical flip) uint8 pairs in the preliminary runs.
SCREEN = (
    (37150, [3, 3, 3, 3, 3, 3, 3, 3], 3267, 584, 517, "680fee148a129e9d"),
    (37151, [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 3062, 588, 547, "3b41f9dd73742f29"),
    (37152, [4, 4, 4, 4, 4, 4], 3334, 582, 591, "5904adf16ba62703"),
    (37153, [3, 3, 3, 3, 3, 3, 2, 2, 2], 3268, 585, 477, "1c0c848f5c31ceb0"),
    (37154, [3, 3, 3, 3, 3, 3, 3, 1, 1, 1], 3223, 586, 525, "8c706ce22cef4f20"),
    (37155, [2, 2, 2, 2, 2, 3, 3, 3, 3, 2], 3269, 586, 507, "1cf8222723483122"),
    (37156, [3, 3, 3, 3, 3, 3, 2, 2, 1, 1], 3246, 586, 475, "d3a3fa24a3e14c9b"),
)


def test(G,p,N,seed,B=256):
    M,left,right,rates=matcher(G,p)
    rng=np.random.Generator(np.random.Philox(seed))
    digest=hashlib.sha256()
    err=0
    flags=[]
    for offset in range(0,N,B):
        n=min(N-offset,B)
        V=rng.integers(D,size=(n,len(rates)),dtype=np.uint64)
        shot,e=np.where(V<rates)
        data=np.zeros((n,M.num_detectors+2),dtype=np.uint8)
        for side in (left,right):np.bitwise_xor.at(data,(shot,side[e]),1)
        pred=M.decode_batch(data[:,:-2])[:,0]
        flags.append(pred!=data[:,-2])
        err+=int(flags[-1].sum())
        digest.update(np.column_stack((pred,data[:,-2])).tobytes())
    packed=np.packbits(np.concatenate(flags),bitorder="little").tobytes()
    return packed, err, digest.hexdigest()[:16]


def preliminary(raw):
    """Repeat the seven exploratory runs, kept separate from inference."""
    layouts={}
    assert len(SCREEN)==len({tuple(row[1]) for row in SCREEN})==7
    for seed,groups,edges,bits,count,prefix in SCREEN:
        graph=mixgraph(raw,25,25,groups)
        assert sum(groups)==24 and len(graph)==edges and bits==24*24+len(groups)
        assert max(max(e) for e in graph)+1==bits
        _,errors,signature=test(graph,F(1,500),4000,seed)
        assert (errors,signature)==(count,prefix), (seed,errors,signature)
        layouts[seed]=groups
        print("Preliminary",seed,groups,errors,"errors in 4000 trials")
    assert len(layouts)==7
    return layouts


def sums(r,d,T,numbers):
    # Recover the detector input from the transmitted words alone.
    # Columns of the absolute record are ordered by time, layer and spatial index.
    n=(d+1)//2
    prev=0; stride=n*(d-1)
    enc=0
    for t in range(T):
        prev^=(r>>(1+stride*t))&((1<<stride)-1)
        y=0
        if t==T-1:
            for i in range(d-1):
                y^=(((prev>>(n*i))&((1<<n)-1)).bit_count()&1)<<i
        else:
            w=0
            for i,g in enumerate(numbers):
                v=(prev>>(n*i))&((1<<n)-1)
                while v:
                    j=(v&-v).bit_length()-1;v&=v-1
                    y^=1<<(w+j*g//n)
                w+=g
        enc|=y<<(t*(d-1))
    # Take differences on Q until T-1. Form first h whole layers at closure.
    w=d-1; cut=(T-1)*w
    x=(enc^(enc<<w))&((1<<cut)-1)
    prev=(enc>>(cut-w))&((1<<w)-1); final=enc>>cut
    t=0; y=0
    for i,g in enumerate(numbers):
        y|=((((prev>>t)&((1<<g)-1)).bit_count()^(final>>i))&1)<<i
        t+=g
    return x|(y<<cut),final

def end_to_end(raw,ns):
    d=T=25
    count=Counter()
    for u,abc in raw.items():
        i,j=u
        x=(int(i==-2)|(2<<j))^(2<<i if i>=0 else 0)
        m,final=sums(x,d,T,ns)
        # A single physical signature changes at most one accumulated row.
        b=x&1;weight=b
        for k in range(24):
            b^=(final>>k)&1
            weight+=b
        assert weight<=1
        if not m:
            assert not (x&1)
            continue
        lo=(m&-m).bit_length()-1
        m^=1<<lo
        if m:
            assert (m&(m-1))==0 and not (x&1)
            pair=lo,m.bit_length()-1
        else:
            pair=(-2 if x&1 else -1,lo)
        count[pair]=tuple(a+b for a,b in zip(count.get(pair,(0,0,0)),abc))
    return dict(count)


def experiment(resample):
    # First project the full detection graph. Independently form absolute
    # readings for each signature, then process just the reported parities.
    raw=geo.geom(25,25)
    assert len(raw)==43513
    def detector(v):
        if v==geo.L:return -2
        if v==geo.R:return -1
        t,i,k=v
        return ((t-1)*24+i-1)*13+k
    pairs={tuple(sorted([detector(u),detector(v)])):abc for (u,v),abc in raw.items()}
    layouts=preliminary(raw)
    for layout,screen_seed,bits,edges,count,seed in [
            ("m3",37150,584,3267,25211,390625301),
            ("control",37153,585,3268,25207,390625302)]:
        assert seed not in layouts
        ns=layouts[screen_seed]
        graph=mixgraph(raw,25,25,ns)
        assert len(graph)==edges and end_to_end(pairs,ns)==graph
        assert matcher(graph,F(1,500))[0].num_detectors==bits
        path=ROOT/"analysis"/("temporal_"+layout+".bin")
        flags=path.read_bytes()
        assert len(flags)==25000 and sum(x.bit_count() for x in flags)==count
        if resample:
            replay,errors,_=test(graph,F(1,500),200000,seed)
            assert replay==flags and errors==count
        print(layout,count,"errors in 200000 trials at full retention")

def finite25():
    from scipy.stats import binom
    from decimal import Decimal, localcontext, ROUND_CEILING
    saved=np.load(ROOT/'analysis/rounds/estimates/reverse_fresh.npz')['loss']
    assert len(saved)==12000
    lb=math.fsum(float(a) for a in saved)/12000-.5*math.sqrt(log(300)/24000)-3e-8
    assert lb>.158122
    print('P lower, Hoeffding',lb)
    # Reverse sum of binomial terms with a separate outward-rounded recurrence.
    with localcontext() as ctx:
        ctx.prec=64
        ctx.rounding=ROUND_CEILING
        for k,ppm,edge in [(25211,128248,3267),(25207,128228,3268)]:
            n=200000
            assert F(edge,2**52)<F(1,10**12)
            p=Decimal(ppm)/10**6-Decimal('1e-12')
            q=1-p
            m=Decimal(comb(n,k))*p**k*q**(n-k)
            s=m
            for i in range(k,0,-1):
                m=m*i*q/((n-i+1)*p)
                s+=m
            assert s*600<1 and abs(float(s)-binom.cdf(k,n,float(p)))<1.e-11
            print('CP upper check',k,float(s))
    assert F(1,300)+F(2,600)<F('.01')
    assert F(158122-128248,10**6)==F('.029874')
    for name in ("prl_main.tex", "prl_supplement.tex"):
        text=(ROOT/name).read_text("utf8")
        numbers=("12.8248", "2.9874") if name=="prl_main.tex" else ("0.158122","0.128248","0.029874")
        assert all(value in text for value in numbers)


def main():
    if not __debug__:
        raise ValueError('Run without -O.')
    start=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resample',action='store_true')
    args=parser.parse_args()
    physical()
    exact_local(3,3,1,2)
    exact_local(5,2,2,2)
    all_paths()
    analytic()
    series()
    finite_reference()
    experiment(args.resample)
    finite25()
    print('OK, elapsed seconds',round(time.monotonic()-start,2))

if __name__=='__main__':
    main()
