"""Retention at 1% for the 24-group strip. Exact graph, local paths and integer bounds."""
import argparse
from pathlib import Path
import sys, hashlib, json, itertools, math, time
from fractions import Fraction as Q
from collections import defaultdict,Counter
from functools import cache
import numpy as np
from scipy.sparse import csr_matrix

def top(q):return math.ceil(q)
def output(*args):print(*args,flush=True)

def grid(j,times=5,layers=None):
    # Derive the graph from counts of odd/even data columns, not a loop over
    # physical sites. Each layer has group sizes (j+1,j,...,j).
    h=2*j if layers is None else layers
    assert 2<=h<48*j and times>=3
    edges=defaultdict(lambda:[0,0,0])
    def loc(i,g,t):
        if i==0:return -2
        if i==h+1:return -1
        return t*24*h+24*(i-1)+g
    def join(a,b,m,x,y,z):
        if a!=b and m>0 and x+y+z>0:
            num=edges[min(a,b),max(a,b)]
            num[0]+=m*x
            num[1]+=m*y
            num[2]+=m*z
    for i in range(1,h+2):
        # Groups seen by the previous and next layer on each column.
        for g in range(24):
            width=j+(g==0)
            parts=[(g,g,width-1,0,1,1),                 # interior even
                   (g,g,width-(g==0)-(g==23),1,1,1)]   # interior odd
            if g==0:parts.append((g,g,1,1,0,1))
            if g==23:parts.append((g,g,1,1,1,0))
            if g:
                prev,nxt=(g,g-1) if i%2 else (g-1,g)
                parts.append((prev,nxt,1,0,1,1))
            for lo,hi,m,par,u,v in parts:
                f=(par+i)%2
                now=4+12*f*u
                following=4+12*f*v
                down=(1-f)*(8*(i!=1)+4*(u+v))
                up=8*f*(i!=1)
                # Aggregate S and S' analytically before visiting the time slices.
                for t in range(times):
                    a=loc(i-1,lo,t)
                    b=loc(i,hi,t)
                    if t==times-1:
                        join(a,b,m,1,2,now+2*following+down+up)
                    else:
                        join(a,b,m,int(t==0),2,now+following*(t>0))
                        join(a,loc(i,hi,t+1),m,0,0,up)
                        join(b,loc(i-1,lo,t+1),m,0,0,down)
            if i<=h:
                one=(not i%2 and g==0) or (i%2 and g==23)
                for t in range(times-1):
                    join(loc(i,g,t),loc(i,g,t+1),1,2*width,0,8*(3*width-one-1))
                if g:
                    for t in range(times):
                        join(loc(i,g,t),loc(i,g-1,min(times-1,t+1)),1,0,0,8)
    return {k:tuple(v) for k,v in edges.items()}

def get(v,h):
    return (1+(v%(24*h))//24,v//(24*h),v%24)

def kind(t,T=5):return 1 if t==0 else 2 if t==T-1 else 0

def costK(abc):
    a,b,c=abc
    return 30*a+10*b+2*c

def geometry():
    # h=8 contains both internal layer parities and both exterior cuts.
    h=8
    e1=grid(1,layers=h)
    e2=grid(2,layers=h)
    e3=grid(360,layers=h)
    assert e1.keys()<=e2.keys()==e3.keys()
    for u,v in e2.keys()-e1.keys():
        i,t,g=get(u,h)
        a,b,c=get(v,h)
        assert g==c and abs(i-a)==abs(t-b)==1
    menus=defaultdict(set)
    all_moves=defaultdict(dict)
    mixed=0
    for k,(u,v) in enumerate(e2):
        v1=e1.get((u,v),(0,0,0))
        v2=e2[u,v]
        v3=e3[u,v]
        assert all(a+359*(b-a)==c for a,b,c in zip(v1,v2,v3))
        K=costK(v1)
        inc=costK(v2)-K
        if u<0:cap=320
        else:
            i,t,g=get(u,h)
            l,s,w=get(v,h)
            if g!=w:
                assert abs(w-g)==1 and v1==v2==v3
                for v0,vv in ((u,v),(v,u)):
                    x,y,z=get(v0,h)
                    a,b,c=get(vv,h)
                    # Pair prices are fixed by edge type and undirected cut parity.
                    if a==x:premium=8
                    elif b==y:premium=0 if max(x,a)%2 else 4
                    else:premium=8 if max(x,a)%2 else 5
                    step=(a-x,b-y,c-z,premium,K)
                    menus[x%2,kind(y)].add(step)
                    all_moves[x,y,z][a,b,c]=(premium,K)
                mixed+=1
                continue
            if i==l:cap=108
            elif s==t:cap=(120,140,268)[kind(s)]
            else:cap=16 if (s-t)*(l-i)>0 else 32
        assert 0<=inc<=cap and K<=2*cap
    assert sum(map(len,menus.values()))==32
    for i,t,g in itertools.product(range(1,h+1),range(5),range(24)):
        # Edge availability must be uniform in the two adjacent groups.
        seen=all_moves[i,t,g]
        expected={(i+x,t+y,g+a):(b,k) for x,y,a,b,k in menus[i%2,kind(t)]
                  if 1<=i+x<=h and 0<=g+a<24}
        assert expected==seen
        for (j,r,z),item in seen.items():
            assert all_moves[j,r,z][i,t,g]==item
    output('Affine graph:',len(e2),'edges,',mixed,'interfaces, 32 directed types')
    return {k:sorted(v) for k,v in menus.items()}

@cache
def rate(abc,p,bits):
    # Rate endpoints found by integer comparisons with the eighth power.
    a,b,c=abc
    frac=(1-2*p)**(8*a)*(1-4*p/3)**(4*b)*(1-16*p/15)**c
    assert 0<frac<1
    m=2**bits
    rhs=frac.numerator*m**8
    q=0
    for w in reversed(range(bits-1)):
        test=q+(1<<w)
        if (m-2*test)**8*frac.denominator>=rhs:q=test
    assert (m-2*q)**8*frac.denominator>=rhs>(m-2*q-2)**8*frac.denominator
    return q

def direct_bias(h,edges):
    # Signed syndrome mass, direct XOR updates in arbitrary-width integers.
    # Exact at the dyadic rate 2^-20. No Fourier transform.
    bits=20
    size=1<<(2*h)
    val=[1]+[0]*(size-1)
    full=1
    # Restrict the active vector to the last possibly changed syndrome bit.
    seen=0
    for mask,sign,k in sorted(edges):
        seen=max(seen,mask.bit_length())
        assert mask<size and k>0
        a=(1<<bits)-k
        b=sign*k
        half=1<<(mask.bit_length()-1)
        for i in range(half):
            t=i^mask
            x,y=val[i],val[t]
            val[i],val[t]=a*x+b*y,a*y+b*x
        full<<=bits
    assert seen==2*h
    n=sum(map(abs,val))
    assert 0<n<full
    return Q(n,full)

def lower():
    vals=[]
    for j in range(1,6):
        d=48*j+1
        h=2*j
        p=Q(31,100*(d+1))
        graph=grid(j,5)
        def slabs(a):
            def loc(u):
                if u<0:return (None,0)
                i,t,g=get(u,h)
                if t in (a,a+1):return g,1<<(i-1+h*(t-a))
                return -9,None
            sub=[[] for _ in range(24)]
            for (u,v),abc in graph.items():
                g,s=loc(u)
                b,w=loc(v)
                if b>=0 and (g==b or g is None):
                    sub[b].append((s^w,-1 if u==-2 else 1,rate(abc,p,20)))
            return Counter(tuple(sorted(x)) for x in sub)
        pieces=slabs(1)
        assert pieces==slabs(2) and len(pieces)==3
        Q0=10**30
        product=Q0
        for edges,mul in pieces.items():
            bias=direct_bias(h,edges)
            for _ in range(mul*((d-2)//2)):
                product=(product*bias.numerator+bias.denominator-1)//bias.denominator
        lo=Q(Q0-product,2*Q0)
        vals.append(lo)
        output('Dyadic direct',d,'error >=',math.floor(10**12*lo)/10**12)
    assert min(vals)>Q(1,100)
    output('Ceiling on feasible retention at d=241 in units 1e-9:',top((1-2*vals[-1])*50/49*10**9))

    return vals

def sample_limits():
    data=json.loads(Path(__file__).with_name('samples.json').read_bytes())
    assert data['noise_scale']=='39/125' and data['tail_denominator']==7000
    assert len(data['results'])==7 and len({x['seed'] for x in data['batches']})==len(data['batches'])==19
    for x in data['results']:
        d,k,n,u=(x[a] for a in ('d','k','n','upper_per_million'))
        group=[b for b in data['batches'] if b['d']==d]
        assert n==sum(b['n'] for b in group) and k==sum(b['k'] for b in group)
        def tail(t):
            return sum(math.comb(n,i)*t**i*(10**6-t)**(n-i) for i in range(k+1))
        assert 7000*tail(u)<=10**(6*n)<7000*tail(u-1)
        g=grid((d-1)//48,5)
        buckets=[[] for _ in range(5)]
        for (a,b),abc in sorted(g.items()):
            t=max(0,a if a>=0 else b)//(d-1)
            buckets[t].append((a,b,rate(abc,Q(39,125*(d+1)),32)+1))
        for t in (2,3):
            delta=(t-1)*(d-1)
            assert buckets[t]==[(i+delta if i>=0 else i,l+delta,w) for i,l,w in buckets[1]]
        dig=hashlib.sha256()
        for idx in range(3):
            for t in range(d):
                tp=0 if t==0 else 4 if t==d-1 else 1
                dx=(t-tp)*(d-1)
                if idx==2:
                    dig.update(np.array([a[2] for a in buckets[tp]],dtype='<u4').tobytes())
                else:
                    dig.update(np.array([a[idx]+(dx if a[idx]>=0 else 0) for a in buckets[tp]],dtype='<i4').tobytes())
        assert all(b['graph']==dig.hexdigest() for b in group),d
        assert all(b['edges']==sum(len(buckets[q]) for q in [0]+[1]*(d-2)+[4]) for b in group)
        output('Sampling graph and tail',d,k,n,u)

    return data['results']

# Independent full-window enumeration. Each letter is a displacement with
# label (in error = high bit). Keep even leading C steps in the unused tail.
from array import array
from heapq import heappop,heappush
dirs=tuple(e for e in itertools.product(range(-1,2),repeat=2) if e!=(0,0))
def charge(x,t):
    return 13 if x==0 else 12 if t==0 else 18 if x*t<0 else 21
def plus(a,b):
    return tuple(x+y for x,y in zip(a,b))
@cache
def smallest(a,b):
    # Maximal number of diagonals minimizes the primary cost. Sorting the
    # increments of 3*i+t in increasing order minimizes the third cost.
    x,t=b[0]-a[0],b[1]-a[1]
    u,v=abs(x),abs(t)
    dz=(x>0)-(x<0)
    dt=(t>0)-(t<0)
    m=min(u,v)
    increments=[3*dz+dt]*m+[3*dz]*(u-m)+[dt]*(v-m)
    z=3*a[0]+a[1]
    pos=0
    for inc in sorted(increments):
        pos+=2*z+inc
        z+=inc
    return (m*charge(dz,dt)+(u-m)*12+(v-m)*13,max(u,v),pos)
@cache
def best(boundary):
    if not boundary:return (0,0,0)
    a=boundary[-1]
    return min(plus(smallest(a,b),best(boundary[:k]+boundary[k+1:-1]))
               for k,b in enumerate(boundary[:-1]))

@cache
def analyze(word,err):
    # Visit selected edges in forward order and translate the final vertex
    # to the origin. A state contains at most five ordinary letters.
    steps=[dirs[a%8] for a in word]
    x,t=-sum(a for a,b in steps),-sum(b for a,b in steps)
    odd=set()
    visited={(x,t)}
    D=L=Z=0
    for a,(dx,dt) in zip(word,steps):
        if (a>=8)==err:
            odd^={(x,t),(x+dx,t+dt)}
            D+=charge(dx,dt)
            L+=1
            Z+=6*x+2*t+3*dx+dt
        x+=dx
        t+=dt
        visited.add((x,t))
    assert (x,t)==(0,0) and len(visited)==len(word)+1
    return frozenset(odd),(D,L,Z),frozenset(visited)

@cache
def allowed(w):
    odd,c,visited=analyze(w,False)
    options=[]
    for label,(dx,dt) in enumerate(dirs):
        if (dx,dt) in visited:continue
        options.append(label+8)
        new=tuple(sorted(odd^{(0,0),(dx,dt)}))
        price=plus(c,(charge(dx,dt),1,3*dx+dt))
        if best(new)==price:options.append(label)
        else:assert best(new)<price
    return options

@cache
def saving(w):
    ends,c,_=analyze(w,True)
    return c[0]-best(tuple(sorted(ends)))[0]

@cache
def other_group(par,a,b,sg):
    # Shortest path on two copies of the actual endpoint rectangle.
    # Pay for one directional change only. The common c0 cancels.
    def inside(x,t):
        return min(0,a)<=x<=max(0,a) and min(0,b)<=t<=max(0,b)
    heap=[(0,0,0,0)]
    seen=set()
    while heap:
        cost,x,t,copy=heappop(heap)
        if (x,t,copy) in seen:continue
        seen.add((x,t,copy))
        if (x,t,copy)==(a,b,1):return cost
        for u,v in dirs:
            if inside(x+u,t+v):
                heappush(heap,(cost+charge(u,v),x+u,t+v,copy))
        if copy==0:
            for u,v,g,s,k in menus[(par+x)%2,0]:
                if sg==g and inside(x+u,t+v):
                    heappush(heap,(cost+s,x+u,t+v,1))
    return math.inf

@cache
def interface_price(points,p,x,t,g):
    return min(best(points[:i]+points[i+1:])[0]+other_group((p+a)%2,x-a,t-b,g)
               for i,(a,b) in enumerate(points))

@cache
def changes(w,err):
    odd,c,_=analyze(w,err)
    odd=tuple(sorted(odd^{(0,0)}))
    return [max(0,c[0]+s-interface_price(odd,p,x,t,g)) for p,r,x,t,g,s,k in types]

def literal_states():
    # Keep the full labelled history and the length of the eligible suffix.
    # k means that only the last k steps can still participate in a saving.
    states=[((),0)]
    idx={states[0]:0}
    dest=array('I')
    labels=array('B')
    refunds=array('B')
    ptr=array('I',[0])
    walls=array('B')
    timebits=Counter()
    begin=bytearray()
    end=bytearray()
    for w,k in states:
        assert k<=min(4,len(w))
        last=w[len(w)-k:]
        tail=w[-4:]
        begin.extend(changes(tail,False))
        end.extend(changes(last,True))
        pts=analyze(w,False)[2]
        walls.append(1+2*int(min(t for x,t in pts)>=0)+4*int(max(t for x,t in pts)<=0))
        timebits[walls[-1]]+=1
        for label in allowed(w):
            use=saving(last+(label,)) if label>=8 else 0
            target=(w[-4:]+(label,),0 if use else min(4,k+1))
            pos=idx.get(target)
            if pos is None:
                pos=len(states)
                idx[target]=pos
                states.append(target)
            dest.append(pos)
            labels.append(label)
            refunds.append(use)
        ptr.append(len(dest))
    single=sorted((w[0],i) for i,(w,k) in enumerate(states) if len(w)==1)
    assert [a for a,i in single]==list(range(16))
    simple=[i for a,i in single]
    assert allowed.cache_info().currsize==244969
    output('Raw histories, joint states, ordinary arcs:',allowed.cache_info().currsize,len(states),len(dest))
    output('Discounted ordinary arcs:',len(dest)-refunds.count(0),'max saved:',max(refunds))
    output('Interface exclusions C, discounts E:',len(begin)-begin.count(0),len(end)-end.count(0))
    output('Time classes:',dict(timebits))
    # For small witnesses we no longer need enumeration caches.
    analyze.cache_clear()
    changes.cache_clear()
    allowed.cache_clear()
    best.cache_clear()
    saving.cache_clear()
    interface_price.cache_clear()
    return (np.frombuffer(dest,'<i4'),np.frombuffer(labels,'u1'),
            np.frombuffer(refunds,'u1'),np.frombuffer(ptr,'<i4'),np.frombuffer(walls,'u1'),
            np.frombuffer(begin,'u1').reshape(-1,len(types)),
            np.frombuffer(end,'u1').reshape(-1,len(types)),simple)

J=360
scale=10**8
alpha=Q(1043,1000)
beta=Q(223,250)
gamma=Q(17,2000)
lam=Q(39,125)/(48*J+2-2*Q(39,125))

@cache
def high(cap):
    s=Q(cap,15)*(J+1)*lam
    y=Q(1)
    for i in range(11,0,-1):y=1-s*y/i
    assert 0<y<1
    return (1-y)/2

@cache
def ordinary(label,r,refund):
    x,t=dirs[label%8]
    if (r==1 and t<0) or (r==2 and t>0):return 0
    cap=108 if not x else (120,140,268)[r] if not t else 16 if x*t>0 else 32
    prob=high(cap)
    cost=charge(x,t)
    if label<8:
        assert not refund
        prob=1-prob
    else:cost=-cost
    return top(scale*alpha**x*prob*beta**(cost+refund))

@cache
def across(step,e,refund):
    x,t,g,extra,K=step
    if e:
        return top(scale*alpha**x*(lam*K/30)*beta**(refund-extra)/gamma)
    assert not refund
    return top(scale*alpha**x*gamma*beta**extra)

def tagmatrix(single):
    # Build the full continuation list on an explicit time interval.
    # Retaining only times t=0,1,2,T-2,T-1 would also suffice.
    assert beta**41>gamma
    fixed=[]
    case_counts=Counter()
    for err in [False,True]:
        for p,r,x,t,g,s,K in types:
            cases=set()
            for time in range(9):
                if kind(time,9)!=r:continue
                time2=time+t
                assert 0<=time2<9
                z=kind(time2,9)
                row=[0]*17
                for l in range(16):
                    dx,dt=dirs[l%8]
                    if not 0<=time2+dt<9:continue
                    discount=0
                    if err==(l>=8):
                        discount=max(0,s+charge(dx,dt)-other_group(p,x+dx,t+dt,g))
                        if discount and not err:continue
                    row[0 if discount else l+1]+=ordinary(l,z,discount)
                for step in menus[(p+x)%2,z]:
                    dx,dt,side,extra,K2=step
                    for nextE in (False,True):
                        refund=0
                        if side+g==0:
                            if (x+dx,t+dt)==(0,0):
                                case_counts['reverse']+=1
                                continue
                            if nextE==err:
                                assert smallest((0,0),(x+dx,t+dt))[0]<=42
                                if not err:
                                    case_counts['CC']+=1
                                    continue
                                refund=40
                                case_counts['EE']+=1
                        row[0]+=across(step,nextE,refund)
                cases.add(tuple(row))
            assert 1<=len(cases)<=3
            fixed.append(list(cases)+[(0,)*17]*(3-len(cases)))
    output('Tag rows and excluded/charged cases:',sum(sum(bool(sum(row)) for row in a) for a in fixed),dict(case_counts))
    return np.array(fixed,dtype=np.int64)

def contraction(data,stress_checks):
    dest,labels,disc,ptr,wall,blocked,price,single=data
    n=len(wall)
    tags=tagmatrix(single)
    nt=tags.shape[0]
    original=np.array([0]+list(map(int,single)))
    rows=[]
    maxrow=int(tags.sum(axis=2).max())
    for r in range(3):
        lut=np.array([[ordinary(l,r,s) if l>=8 or not s else 0
                      for s in range(int(disc.max())+1)] for l in range(16)],dtype=np.int64)
        local=csr_matrix((lut[labels,disc],dest.copy(),ptr.copy()),shape=(n,n))
        usable=(wall & (1<<r))!=0
        choices=[]
        for par in range(2):
            small=[np.zeros(n,np.int64)]
            cols=[0]
            for k,(p,r0,*step) in enumerate(types):
                if (p,r0)!=(par,r):continue
                step=tuple(step)
                cols.extend([n+k,n+len(types)+k])
                small.append((blocked[:,k]==0)*np.int64(across(step,False,0)))
                small.append((price[:,k]==0)*np.int64(across(step,True,0)))
                saved=np.array([0]+[across(step,True,a) for a in range(1,1+int(max(price[:,k])))],np.int64)
                small[0]+=saved[price[:,k]]
            extra=csr_matrix(np.stack(small,axis=1))
            maxrow=max(maxrow,int((local.sum(axis=1)+extra.sum(axis=1)).max()))
            choices.append((extra,np.array(cols)))
        rows.append((local,usable,choices))
    assert maxrow<10*scale
    def apply(v):
        assert int(v.max())*maxrow+scale<2**63 and v.min()>0
        new=np.zeros_like(v)
        for local,valid,choices in rows:
            same=local@v[:n]
            for other,parts in choices:
                cost=same+other@v[parts]
                np.maximum(new[:n],cost,out=new[:n],where=valid)
        new[n:]=(tags@v[original]).max(axis=1)
        return new
    v=np.full(n+nt,scale,dtype=np.int64)
    for _ in range(40):
        v=(apply(v)+scale-1)//scale
    y=apply(v)
    worst=max(range(len(v)),key=lambda i:Q(int(y[i]),int(v[i])))
    rate=Q(int(y[worst]),scale*int(v[worst]))
    output('Full certificate',len(v),'states, empty and min:',v[0],min(v))
    output('Worst ratio',str(rate),'ceil',top(scale*rate),'maximum row sum',maxrow)
    assert rate < Q(9997,10000) and int(v[0])<42*int(v.min())
    # Check the certificate only after constructing the vector.
    assert top(scale*rate)==99963217 and v[0]==231799266 and v.min()==5558572
    eta=Q(9997,10000)
    b=Q(1,4)+4*Q(320,30)*(J+1)*lam
    assert b<Q(53,100)
    U=24*(48*J+1)*42*Q(53,100)**2/(1-eta)*(eta/alpha)**(2*J-1)
    assert top(10**12*U)==938319527
    assert Q(48*J+49,48*J+1)*(eta/alpha)**2<1
    output('Upper in 1e-12 units',top(10**12*U),'beta^41',float(beta**41),'terminal bound',float(b))
    # Negative controls. Each complete row has <=16+2*8 terms, rounded
    # upwards by <1 integer unit apiece. Remove the maximum possible excess.
    assert max(map(len,menus.values()))<=8
    def stress(name,op,count):
        x=np.full(count,scale,dtype=np.int64)
        for q in range(40):
            assert 5*scale*int(x.max())+scale<2**63 and x.min()>0
            y=op(x)
            lo=((y-32*int(x.max()))//x).min()
            if lo>scale:
                output(name,'lower expansion x1e8',lo,'iteration',q)
                return
            x=(y+scale-1)//scale
            if x.max()>10*scale:x=(x+9)//10
        output(name,'inconclusive')
    if stress_checks:
        # Forget the previous group at every switch, retaining the other tests.
        total={r:max(sum(across(step,False,0)+across(step,True,0) for step in menus[p,r])
                     for p in (0,1)) for r in range(3)}
        assert maxrow+max(total.values())<5*scale
        def plain(x):
            y=np.zeros(n,dtype=np.int64)
            for r,(local,valid,_) in enumerate(rows):
                np.maximum(y,local@x+total[r]*x[0],out=y,where=valid)
            return y
        stress('Unconditional restart',plain,n)
        # Keep all transitions as before but pay no savings on ordinary words.
        for r,(_,valid,choices) in enumerate(rows):
            uncut=np.array([ordinary(l,r,0) for l in range(16)],dtype=np.int64)
            expanded=csr_matrix((uncut[labels],dest.copy(),ptr.copy()),shape=(n,n))
            assert int(expanded.sum(axis=1).max())+maxrow<5*scale
            rows[r]=(expanded,valid,choices)
        stress('No ordinary savings',apply,n+nt)
    return rate,U

def vertices(j,h,T):
    # A check graph made from the column census. Index by physical coordinates.
    within=set()
    acrosss=defaultdict(list)
    for a,b in grid(j,T,h):
        if a<0:continue
        for u,v in ((a,b),(b,a)):
            A=get(u,h)
            B=get(v,h)
            i,t,g=A
            r,y,z=B
            if g==z:within.add((A,B))
            else:
                extra=8 if i==r else (0 if max(i,r)%2 else 4) if t==y else (8 if max(i,r)%2 else 5)
                acrosss[A].append((B,extra))
    return within,acrosss

def rectangles():
    # Compare each finite one-change shortcut to a real single-interface
    # realization, including corners on the initial and closing slices.
    h,T=14,13
    within,mx=vertices(360,h,T)
    for i,t,g in itertools.product(range(1,h+1),range(T),range(24)):
        for a,b in dirs:
            if 1<=i+a<=h and 0<=t+b<T:
                assert ((i,t,g),(i+a,t+b,g)) in within
    n=direct=extra=unavailable=0
    for a,b,sign,p in itertools.product(range(-5,6),range(-5,6),(-1,1),range(2)):
        test=other_group(p,a,b,sign)
        lo=[x for x in range(1,h+1) if 1<=x+a<=h and x%2==p]
        for i in (lo[0],lo[-1]):
            for t in {-min(b,0),T-1-max(b,0),6}:
                xs=range(min(i,i+a),max(i,i+a)+1)
                ts=range(min(t,t+b),max(t,t+b)+1)
                for g in ((0,7,22) if sign==1 else (1,8,23)):
                    n+=1
                    premium=math.inf
                    for r,y in itertools.product(xs,ts):
                        for (z,u,l),addon in mx[r,y,g]:
                            if z in xs and u in ts and l==g+sign:
                                trial=smallest((i,t),(r,y))[0]+addon+smallest((z,u),(i+a,t+b))[0]
                                premium=min(premium,trial)
                    assert test>=premium,(a,b,i,t,g,sign,test,premium)
                    if test==math.inf:unavailable+=1
                    elif test==premium:direct+=1
                    else:extra+=1
    assert n==unavailable+direct+extra
    output('Physical rectangles checked, same cheapest, physical cheaper, unused:',n,direct,extra,unavailable)

def overlap_examples():
    # All steps of both examples are present in the actual graph at j=360.
    j=360
    h=2*j
    target=j+1
    # Interior times 2,3 have the same incident edges for T>=5.
    G=grid(j,5,h)
    def v(i,t,g):return 24*(h*t+i-1)+g
    def edge(a,b):
        assert (min(a,b),max(a,b)) in G
    cases=[]
    assert beta**42<gamma<beta**41
    for cross in (False,True):
        path=[-2]
        for i in range(1,h+1):
            if cross:
                path.append(v(i,2,6+min(i-1,8)%2))
            else:
                path.append(v(i,2+min(i-1,4)%2,6))
        path.append(-1)
        assert len(set(path))==h+2
        for a,b in zip(path,path[1:]):edge(a,b)
        # E up to layer j+1; C from the other terminal to that layer.
        # Every internal edge costs >=12 per layer. C is globally optimal.
        assert path[target]==v(target,2,6)
        chargeC=12*(j-1)
        if cross:
            gains=[]
            for i in range(1,9,2):
                assert get(path[i],h)[2]==get(path[i+2],h)[2]
                gains.append(40)
            assert 8*42+16+12*(j-8)-7*40 < chargeC
            assert 8*41+16+12*(j-8)-sum(gains) >= chargeC
            cases.append(('eight group changes',sum(gains),280))
        else:
            w=tuple(8+dirs.index((1,s)) for s in (1,-1,1,-1))
            assert all(saving(w[i:i+2])==15 for i in range(3))
            assert saving(w)==30
            assert 78+12*(j-4)-45 < chargeC <= 78+12*(j-4)-30
            cases.append(('four diagonals',30,45))
    output('Physical counterexamples to overlapping savings (valid, invalid):',cases)

def whole():
    # Posterior-bias argument for the whole-layer map, check its constants.
    s=Q(31,100)/(15*50)
    for k,w in ((60*49-24,Q(3,10)),(54*49+22,Q(1,3))):
        assert w*sum((s*k)**i/math.factorial(i) for i in range(9))>1
    wa,wb,tilt=Q(3,10),Q(1,3),Q(4,3)
    assert wa*tilt*10+2*wb*9<=10
    assert wa*8/tilt+2*wb*9<=8
    assert wa*tilt*10+wa*8/tilt+wb*9<=9
    assert (1-49*wa/tilt**48)/2>Q(4999926,10**7)
    output('Whole-layer bias bound checked at d=49 and decreasing thereafter.')


def dec(n,digits):
    return f"{n//10**digits}.{n%10**digits:0{digits}d}"


def typeset(samples,lower_bounds,rate,U):
    assert [s['d'] for s in samples]==[337,481,577,625,673,721,769]
    proved=[s['d'] for s in samples if s['upper_per_million']<=10_000]
    assert proved==[673,721,769]
    values={
        'stStart':f"{48*J+1:,}".replace(',','{,}'),
        'stRate':dec(top(rate*scale),8),
        'stCap':dec(top(U*10**7),5),
        'stLimit':dec(samples[4]['upper_per_million'],4),
        'stLower':dec(math.floor(lower_bounds[-1]*10**7),5),
        'stFirst':str(min(proved)),
    }
    def row(head,cells):
        return head+' & '+' & '.join(cells)+r'\\'+'\n'
    tab=row(r'\(d=T\)',[str(z['d']) for z in samples])
    tab+=r'\midrule'+'\n'
    tab+=row('Failures',[str(z['k']) for z in samples])
    tab+=row('Trials',[f"{z['n']:,}" for z in samples])
    tab+=row(r'Upper limit (\%)',[dec(z['upper_per_million'],4) for z in samples])
    return values,{'si_strip.tex':tab}


def verify(stress=False):
    global menus,types
    samples=sample_limits()
    whole()
    menus=geometry()
    types=[(p,r,*step) for (p,r),moves in menus.items() for step in moves]
    rectangles()
    overlap_examples()
    limits=lower()
    rate,U=contraction(literal_states(),stress)
    return typeset(samples,limits,rate,U)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stress',action='store_true',help='Check two weaker path counts.')
    parser.add_argument('--typeset',action='store_true',help='Return the computed table and constants as JSON.')
    args=parser.parse_args()
    if args.typeset:
        def output(*args):print(*args,file=sys.stderr,flush=True)
    start=time.perf_counter()
    results=verify(args.stress)
    output('Checked in',round(time.perf_counter()-start,1),'seconds')
    print(json.dumps(results))
