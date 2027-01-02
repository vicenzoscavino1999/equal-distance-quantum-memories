"""Check physical edge signatures, the open time boundary and conditional histories."""
import itertools
import math
from math import log1p
import stim
import numpy as np
import scaling as geo
from collections import Counter,defaultdict
from fractions import Fraction as F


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



if __name__=='__main__':
    if not __debug__:
        raise ValueError('Run without -O.')
    physical()
    exact_local(3,3,1,2)
    exact_local(5,2,2,2)
    all_paths()
