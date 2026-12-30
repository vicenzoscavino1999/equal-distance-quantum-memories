"""Exact fixed-width message checks on the two released Kunlun [[18,6,3]]
one-cycle decoder models. No experimental outcomes are read.
Requires Python 3.12+, NumPy, and inputs.json next to this script.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import math, json
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
here=Path(__file__).resolve().parent
DATA=here/'inputs.json'
DIGEST='cca4360b293726b5fd8a0da2f1eff057b7da91d8e096dc077fdbdf8999cfb47b'

def columns(base):
    assert sha256(DATA.read_bytes()).hexdigest()==DIGEST
    h=json.loads(DATA.read_text('utf8'))
    z,ph=h[base+'zero']
    assert 0<F(float.fromhex(ph))<1
    assert sorted([z]+[c[3] for c in h[base]])==list(range(79))
    ret=[]
    for detector,label,ph,_ in h[base]:
        assert detector==sorted(set(detector)) and 0<=label<64
        s=sum(1<<j for j in detector)
        p=F(float.fromhex(ph))
        assert 0<p<F(1,2) and 0<s<4096
        ret.append((s,label,p))
    assert len({s for s,l,p in ret})==len(ret)==78
    assert len(reduce_rows([s for s,l,p in ret]))==12
    assert len(reduce_rows([s*64+l for s,l,p in ret]))==18
    return ret

def dot(u,v):return (u&v).bit_count()&1

def reduce_rows(v):
    basis={}
    for x in v:
        for k in sorted(basis,reverse=True):
            if x&k:x^=basis[k]
        if x:
            h=1<<(x.bit_length()-1)
            for k in basis:
                if basis[k]&h:basis[k]^=x
            basis[h]=x
    return tuple(sorted(basis.values()))

def span(rows):
    v=[0]
    for r in rows:
        v+=[r^x for x in v]
    return v

def perp(K):
    pivots=[1<<(v.bit_length()-1) for v in K]
    A=tuple(i+sum(b for b,v in zip(pivots,K) if v&i)
            for i in [1<<j for j in range(12)] if i not in pivots)
    assert all(not dot(e,u) for e in A for u in K)
    return A

def forbidden(c):
    levels=[{}, {}, {}, {}]
    for d in range(1,4):
        for seq in combinations(range(len(c)),d):
            s=l=0
            for j in seq:
                s^=c[j][0]
                l^=c[j][1]
            if l:
                levels[d].setdefault(s,[]).append(seq)
    bad=set(levels[1])|set(levels[2])
    assert 0 not in bad and 0 in levels[3]
    return bad,levels

def distance(K,levels):
    v=span(K)
    return next(i for i in (1,2,3) if any(x in levels[i] for x in v))

def admissible(base,bad):
    # In X (u,0), in Z (0,v), is forbidden for every nonzero u or v.
    # Thus K is the graph of f:W -> F2^6, over the other slice.
    def pack(x,y):
        return (x*64+y) if base=='X' else (y*64+x)
    allow=[[y for y in range(64) if pack(x,y) not in bad] for x in range(64)]
    assert allow[0]==[0]
    shifts=[[sum(1<<(v^z) for v in good) for z in range(64)] for good in allow]
    def solve(domain):
        # Pick a basis for the domain, using the shortest lists first.
        H=[0]
        rows=[]
        for x in sorted(domain,key=lambda x:(len(allow[x]),x)):
            if x not in H:
                H.extend([u^x for u in H])
                rows.append(x)
        assert sorted(H)==sorted(domain)
        shift=[shifts[x] for x in H]
        # Assign f on successive basis vectors. Check ALL newly forced values.
        def rec(depth,ys,B):
            if depth==len(rows):
                yield reduce_rows(B)
                return
            m=len(ys)
            valid=(1<<64)-1
            for k,y in enumerate(ys):
                valid&=shift[m+k][y]
                if valid==0:return
            while valid:
                bit=valid&-valid
                valid^=bit
                z=bit.bit_length()-1
                yield from rec(depth+1,ys+[y^z for y in ys],B+[pack(rows[depth],z)])
        yield from rec(0,[0],[])
    allK=[]
    cnt=[]
    for h in range(64):
        domain=[x for x in range(64) if not dot(h,x)]
        newly=list(solve(domain))
        cnt.append(len(newly))
        if h==0:
            assert not newly
        allK+=newly
    assert len(set(allK))==len(allK)
    assert all(len(K)==5 and not bad.intersection(span(K)) for K in allK)
    assert cnt[1:].count(0)>0
    return sorted(allK),cnt,allow,solve

def raw_law(c):
    """Full joint law in order (12-bit detector string,6-bit logical word).
    The input probabilities are the exact dyadic numbers in the source."""
    m=1<<18
    ids=np.arange(m,dtype=np.uint32)
    parity=np.array([i.bit_count()&1 for i in range(m)],dtype=np.uint8)
    H=np.ones(m,dtype=object)
    terms=[((s<<6)|l,1-2*p) for s,l,p in c]
    den=math.prod(t.denominator for _,t in terms)
    for j in range(0,len(c),6):
        batch=terms[j:j+6]
        lookup=np.array([math.prod(t.numerator if (pattern>>i)&1 else t.denominator
                  for i,(_,t) in enumerate(batch)) for pattern in range(1<<len(batch))],dtype=object)
        pat=sum((parity[ids&w]<<i for i,(w,_) in enumerate(batch)))
        H*=lookup[pat]
    assert H[0]==den
    stride=1
    while stride<m:
        a=H.reshape(-1,2,stride)
        x=a[:,0].copy()
        a[:,0]+=a[:,1]
        a[:,1]=x-a[:,1]
        stride*=2
    assert min(H)>0 and sum(H)==den*m and all(not (x&(m-1)) for x in H)
    assert den&(den-1)==0
    return (H>>18).reshape(4096,64),den

def indexing(K):
    A=perp(K)
    images=[sum(1<<j for j,r in enumerate(A) if (r>>i)&1) for i in range(12)]
    assert len(reduce_rows(images))==len(A)
    idx=np.asarray(span(images),dtype=int)
    assert set(np.flatnonzero(idx==0))==set(span(K))
    return idx

def positive(c,K):
    # Forward convolution with integer numerators, only after projection.
    idx=indexing(K)
    n=(4096>>len(K))*64
    a=np.zeros(n,dtype=object)
    a[0]=1
    ids=np.arange(n,dtype=int)
    den=1
    for d,l,p in c:
        r=p.numerator
        h=p.denominator
        a=a*(h-r)+a[ids^((int(idx[d])<<6)|l)]*r
        den*=h
    assert sum(a)==den
    return a.reshape(-1,64),den

def summarize(J,D):
    """Exact fractional knapsack and supporting line at q=9/10."""
    assert sum(J.ravel())==D
    w=J.sum(axis=1).tolist()
    y=J.argmax(axis=1)
    e=[s-J[i,y[i]] for i,s in enumerate(w)]
    perm=sorted(range(len(e)),key=lambda i:F(e[i],w[i]))
    total=9*D
    used=paid=0
    for i in perm:
        if 10*(used+w[i])>=total:
            break
        used+=w[i]
        paid+=e[i]
    r=F(10*w[i]*paid+e[i]*(total-10*used),total*w[i])
    val=F(e[i],w[i])
    assert r==val+F(10*sum(min(0,u*w[i]-e[i]*v) for u,v in zip(e,w)),total*w[i])
    return dict(r90=str(r),r100=str(F(sum(e),D)),cutoff=str(val),
         portion=str(F(total-10*used,10*w[i])),order=perm,
         logical=list(map(int,y)))

def exact_record(c,J,D,K):
    idx=indexing(K)
    Z=np.zeros((4096>>len(K),64),dtype=object)
    np.add.at(Z,idx,J)
    W,E=positive(c,K)
    assert E%D==0 and np.array_equal(Z*(E//D),W)
    result=summarize(Z,D)
    result.update(kernel=K,encode=perp(K))
    return result

D0=1<<62
def screen(J,D,baselist):
    # Use exact lower cells for speed, never a floating-point decision.
    assert D&(D-1)==0 and D>D0
    lower=(J>>(D.bit_length()-1-62)).astype(np.int64)
    loss=D0-int(lower.sum())
    assert 0<=loss<lower.size and np.min(lower)>0
    ids=np.arange(4096,dtype=np.int32)
    records=[]
    minpred=minorder=1<<50
    for j in range(0,len(baselist),16):
        part=baselist[j:j+16]
        b=len(part)
        piv=np.array([sum(1<<(s.bit_length()-1) for s in K) for K in part])
        rep=np.where((ids[None,:]&piv[:,None])==0)[1].reshape(b,128)
        S=np.array([span(K) for K in part],dtype=np.int32)
        loo=rep[:,:,None]^S[:,None,:]
        joint=np.zeros((b,128,64),dtype=np.int64)
        # Each (s,l) occurs exactly once for each kernel; every partial sum <=2^62.
        for k in range(32):
            joint+=lower[loo[:,:,k]]
        weight=joint.sum(axis=2)
        assert np.all(weight.sum(axis=1)==D0-loss)
        win=joint.argmax(axis=2)
        pmax=joint.max(axis=2)
        err=weight-pmax
        joint[np.arange(b)[:,None],np.arange(128)[None,:],win]=-1
        margins=pmax-joint.max(axis=2)
        guess=np.argsort(err/weight,axis=1)
        sorted_weight=np.take_along_axis(weight,guess,axis=1).tolist()
        sorted_error=np.take_along_axis(err,guess,axis=1).tolist()
        for K,ws,es,ms,us in zip(part,sorted_weight,sorted_error,margins.tolist(),weight.tolist()):
            assert all(m>32 for m in ms)
            minpred=min(minpred,min(((m-32)<<50)//(u+2048) for m,u in zip(ms,us)))
            for i in range(127):
                # Upper posterior bound for i must lie below lower bound for i+1.
                u,v=ws[i]+2048,ws[i+1]+2048
                gap=es[i+1]*u-(es[i]+2048)*v
                assert gap>0
                minorder=min(minorder,(gap<<50)//(u*v))
            used=paid=0
            for w,e in zip(ws,es):
                if 10*(used+w)>=9*D0:
                    break
                used+=w
                paid+=e
            assert 10*(used+loss)<9*D0<=10*(used+w)
            r90=F(10*paid*w+(9*D0-10*used)*e,9*D0*w)
            penalties=tuple(sum(max(0,t*w-100000*e) for w,e in zip(ws,es))
                            for t in (77447,76855,75835))
            records.append((r90,F(sum(es),D0),K,penalties))
    stats={'deficit':loss,'units':D0,'pred_lb':str(F(minpred,1<<50)),
           'order_lb':str(F(minorder,1<<50)),'count':len(records)}
    return records,stats

SUM6=tuple(65<<i for i in range(6))
def dim_sum(K):
    # Independent XOR forms determined by AS are those orthogonal
    # to the image of K under (u,v) -> u+v.
    return 6-len(reduce_rows([(v>>6)^(v&63) for v in K]))

def extras(c,bad,levels):
    diag=[i for i in range(1,64) if 65*i in bad]
    assert all((65*i not in levels[1]) for i in range(1,64))
    assert distance(SUM6,levels)==2
    span6=set(span(SUM6))
    refine={reduce_rows(i*65 for i in range(1,64) if not dot(i,h)):h for h in range(1,64)}
    assert len(refine)==63
    good=[]
    for K,h in refine.items():
        assert dim_sum(K)==6
        assert set(span(K))<span6 and len(K)==5
        assert (distance(K,levels)==3)==all(dot(h,v) for v in diag)
        if distance(K,levels)==3:good.append(h)
    double={reduce_rows((j,k)) for j,k in combinations(range(1,64),2)
                 if all(dot(j,i) or dot(k,i) for i in diag)}
    return refine,diag,good,sorted(double)

def nonlinear(base,allow,levels):
    # Necessity if every translate of a marked displacement must be separated.
    # The first slice x=0 contains 64 mutually conflicting words. In a
    # 64-color solution, every color occurs exactly once at each x.
    domain=[1,2,16] if base=='X' else [16,8,1,2,9]
    states=[()]
    sizes=[]
    for t,x in enumerate(domain):
        states=[row+(z,) for row in states for z in allow[x]
                if all((z^w) in allow[x^y] for y,w in zip(domain[:t],row))]
        sizes.append(len(states))
    assert not states
    # A weak anchored test can always be passed by a single nonzero flag.
    assert 0 not in levels[1] and 0 not in levels[2] and 0 in levels[3]
    return {'slices':[0]+domain,'states':sizes,'min_colors_lb':math.ceil(64*(1+len(domain))/len(domain))}

def geo(base,c):
    bad,L=forbidden(c)
    K,cnt,allow,_=admissible(base,bad)
    refine,diag,one,two=extras(c,bad,L)
    assert (len(K),len(one),len(two))==((4268,0,48) if base=='X' else (19001,8,284))
    assert set(K)&set(refine)=={k for k,h in refine.items() if h in one}
    assert all((k in refine)==(dim_sum(k)==6) for k in K)
    assert all(any(dot(a,i) for a in ((17,34) if base=='X' else (25,))) for i in diag)
    if base=='X':assert {1,2,3}<=set(diag)
    assert len({0}|{l for s,l,p in c})==19
    m=[0]*7
    for k in K:m[dim_sum(k)]+=1
    report={'forbidden':len(bad),'count_pairs':sum(map(len,L[2].values())),
            'singleton_syndromes':len(L[1]), 'pair_syndromes':len(L[2]),
            'common':len(L[1].keys()&L[2].keys()),
            'invisible_triples':len(L[3][0]),'example_triple':L[3][0][0],
            'count_by_normal':cnt, 'xor_dimensions':m,'kernels':len(K),
            'kernels_sha256':sha256(json.dumps(K,separators=(',',':')).encode()).hexdigest(),
            'diagonal_pairs':{a:L[2][65*a] for a in diag},'one':one,'two_count':len(two),
            'nonlinear':nonlinear(base,allow,L)}
    return K,refine,L,report

def bound_dual(raw,grid,loss):
    # For threshold grid / 100000, overestimate the gain term in the
    # dual. A missing unit of mass can only increase it by grid/100000.
    return F(raw+grid*loss,100000*D0)

def compare_grid(scores,stats,c,D,J):
    # Returns an exact winner plus certified gaps to the remaining class.
    d=stats['deficit']
    bounds=[]
    for j in (0,1):
        z=sorted((r[j],r[2]) for r in scores)
        gap=z[1][0]-z[0][0]
        eps=F(10*d,9*D0) if not j else F(d,D0)
        assert gap>2*eps
        bounds.append((z[0][1],z[1][1],str(gap-2*eps)))
    assert bounds[0][0]==bounds[1][0]
    K=bounds[0][0]
    exact=exact_record(c,J,D,K)
    best=next(s for s in scores if s[2]==K)
    assert abs(F(exact['r90'])-best[0])<=F(10*d,9*D0)
    assert 0<=F(exact['r100'])-best[1]<=F(d,D0)
    exact['gaps']=bounds
    return exact

def classify(scores,st,ksel,reference,grid):
    # C_ref is convex, hence below the chord between 90% and 100%.
    # One affine lower bound, common to all ksel, suffices on this interval.
    i=(77447,76855,75835).index(grid)
    strong,K=max((s[3][i],s[2]) for s in scores if s[2] in ksel)
    penalty=bound_dual(strong,grid,st['deficit'])
    t=F(grid,100000)
    margins=[t-penalty/q-F(reference[name]) for q,name in [(F(9,10),'r90'),(F(1),'r100')]]
    assert len([s for s in scores if s[2] in ksel])==len(ksel)
    assert min(margins)>0
    return {'grid':grid,'penalty_upper':str(penalty),'maximizer':K,
           'count':len(ksel),'guaranteed_risk_gap':str(min(margins))}

def one_layer(K):
    # rank of the subspace of outputs generated by wires and XORs of two bits
    g={sum((1<<j) for j,m in enumerate(K) if m>>i&1) for i in range(12)}-{0}
    return 12-len(g)

def count_extra(L,K):
    d=distance(K,L)
    return [d,sum(len(L[d].get(y,())) for y in span(K))]

def direct_check(c,K):
    V,D=positive(c,K)
    return {k:v for k,v in summarize(V,D).items() if k in ('r90','r100')}

def diagram(base):
    c=columns(base)
    Ks,ex,L,geo_info=geo(base,c)
    print(base,'geometry',geo_info['kernels'],geo_info['nonlinear'],flush=True)
    geo_info['one_layer']=dict(Counter(one_layer(K) for K in Ks))
    assert max(geo_info['one_layer'])==(4 if base=='X' else 6)
    pair=(17,34) if base=='X' else (1,18)
    out=SUM6+pair
    assert len(reduce_rows(out))==8 and all(0<v.bit_count()<=2 for v in out)
    assert distance(perp(reduce_rows(out)),L)==3
    geo_info['eight_bit_output']=out
    J,D=raw_law(c)
    records,checks=screen(J,D,sorted(set(Ks)|set(ex)))
    first=set(Ks)
    keep3=[s for s in records if s[2] in first]
    keepX=[s for s in records if s[2] in ex]
    assert len(keep3)==len(Ks) and len(keepX)==63
    best=compare_grid(keep3,checks,c,D,J)
    alt=compare_grid(keepX,checks,c,D,J)
    six=exact_record(c,J,D,SUM6)
    delta=checks['deficit']
    eps=F(10*delta,9*D0)
    assert eps<F(32,10**15)
    A=best['kernel']
    B=alt['kernel']
    assert ex[B]==(2 if base=='X' else 16)
    assert distance(A,L)==3 and distance(B,L)==2
    assert dim_sum(A)==(5 if base=='X' else 6)
    assert all(len(reduce_rows([v&63 for v in r['encode']]))==6
           and len(reduce_rows([v>>6 for v in r['encode']]))==6 for r in [best,alt,six])
    for tag,record in [('best',best),('alt',alt),('six',six)]:
        K=record['kernel']
        record['leading']=count_extra(L,K)
        record['xor_mask']=ex.get(K)
        record['preserved_sums']=dim_sum(K)
        record['one_layer']=one_layer(K)
        print(base,tag,K,record['leading'],record['xor_mask'],record['preserved_sums'],
              float(F(record['r90'])*100),float(F(record['r100'])*100),flush=True)
    for i,name in enumerate(('r90','r100')):
        v=F(best[name])
        assert all(abs(s[i]-v)>eps for s in keepX if s[2]!=A)
        better=sorted(ex[s[2]] for s in keepX if s[2]!=A and s[i]<v)
        assert better==(list(range(1,64)) if base=='X' else [8,9,16,24])
        checks[name+'_better_masks']=better
    stats={}
    for g in range(1,7):
        bucket=[s for s in keep3 if dim_sum(s[2])==g]
        if not bucket:continue
        bucket.sort()
        lo=bucket[0]
        assert len(bucket)==1 or bucket[1][0]-lo[0]>2*eps
        stats[g]=dict(n=len(bucket),best_kernel=lo[2],min_lo=str(lo[0]-eps),min_hi=str(lo[0]+eps))
    # Lower bounds use only the rounded-down law. Independently check
    # each extremal penalty by comparing the exact masses at that kernel.
    away=first-set(ex)
    cert=[classify(keep3,checks,away,six,77447 if base=='X' else 76855)]
    if base=='Z':
        cert.append(classify(keep3,checks,first,alt,75835))
    for a in cert:
        t=a['grid']
        limiting=a['maximizer']
        joint,E=positive(c,limiting)
        exact=F(sum(max(0,100000*max(row)-(100000-t)*sum(row)) for row in joint),100000*E)
        assert exact<=F(a['penalty_upper'])<exact+F(2*delta,D0)
        print('uniform q',a['count'],a['maximizer'],float(F(a['guaranteed_risk_gap'])*100),flush=True)
    # Record exact values for the two bases under the very same output rule.
    common=next(K for K,h in ex.items() if h==16)
    same=direct_check(c,common)
    same['kernel']=common
    assert distance(common,L)==2 and one_layer(common)==7
    assert F(same['r90'])<F(best['r90'])
    # Small-yield counterexample: zero is the unique lowest-risk output for both.
    for a in [best,alt]:
        assert a['order'][0]==0
        V,E=positive(c,a['kernel'])
        assert 5*sum(V[0])>E
        a['p0']=str(F(sum(V[0]),E))
        a['low']=str(F(sum(V[0])-max(V[0]),sum(V[0])))
    assert F(best['low'])<F(alt['low'])
    # Uniform rescaling is a new model, not a new hardware calibration.
    scaled={}
    divs=[F(1,16),F(1,8)] if base=='X' else [F(1,4),F(1,2),F(3,4)]
    for u in divs:
        a,b=[direct_check([(s,l,p*u)for s,l,p in c],k)['r90'] for k in (A,B)]
        scaled[str(u)]=[a,b]
    scaled['1']=[best['r90'],alt['r90']]
    signs=[F(x)<F(y) for x,y in scaled.values()]
    assert signs==([True,False,False] if base=='X' else [True,False,True,False])
    print('scale differences in pp',[(k,100*float(F(x)-F(y))) for k,(x,y) in scaled.items()],flush=True)
    return dict(geometry=geo_info,screen=checks,group_by_recovered_sums=stats,
                distance3=best,extra=alt,six=six,uniform=cert,common_16=same,scaled=scaled)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    report={'inputs_sha256':DIGEST,'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest()}
    for b in 'XZ':report[b]=diagram(b)
    content=(json.dumps(report,sort_keys=True,indent=1)+'\n').encode('ascii')
    if args.output:
        with args.output.open('xb') as f:f.write(content)
    if args.check:
        assert args.check.read_bytes()==content
    print('Results SHA-256',sha256(content).hexdigest())

if __name__=='__main__':main()
