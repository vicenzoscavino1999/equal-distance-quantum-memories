"""Block-paired, retrospective validation of the two Kunlun [[18,6,3]] files.
The circuit model fixes the policies before comparison with the recorded outcomes.
"""
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
import os, json, argparse, math
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import kunlun_model
if not __debug__:raise RuntimeError('Assertions must be enabled.')
here=Path(__file__).resolve().parent
def sha(p):return sha256(p.read_bytes()).hexdigest()
src=here/'sources.json'
ref=here/'kunlun_model.json'
assert sha(src)=='842d282ddeb0ad47a30f0f5e8bc8ed26f6fd99000e9984f4010fd539f9480a13'
assert sha(ref)=='58e6a44eab86e0792163d64aa9c6aab3e4cef95f09d3e16be18acf62c91f55a2'
sources=json.loads(src.read_bytes())
model_data=json.loads(ref.read_bytes())
assert sha(here/'kunlun_model.py')==model_data['source_sha256']
NAMES=['D7','B7','B6','F12','M16']
def raw(b):
    path=here/(b+'.bin')
    assert sha(path)==sources[b]['joint_rows_sha256']
    x=np.fromfile(path,dtype='<u4').astype(np.int64)
    assert len(x)==sum(sources[b]['groups']) and 0<=x.min()<=x.max()<2**18
    return x

def decode_table(b,J,D):
    tables={}
    # Compute the model cut as an order statistic of the model masses.
    # No code here sees the distribution of observations.
    for name,tag in zip(NAMES,('distance3','extra','six',None,'common_16')):
        rec=model_data[b][tag] if tag else {}
        K=tuple(rec.get('kernel',()))
        idx=kunlun_model.indexing(K)
        n=4096>>len(K)
        Z=np.zeros((n,64),dtype=object)
        np.add.at(Z,idx,J)
        m=kunlun_model.summarize(Z,D)
        for k in m:
            if k in rec:assert m[k]==rec[k]
        mass=Z.sum(axis=1).tolist()
        pred=np.array(m['logical'])
        err=[x-Z[i,pred[i]] for i,x in enumerate(mass)]
        po=m['order']
        assert all(err[i]*mass[j]<err[j]*mass[i] for i,j in zip(po,po[1:]))
        assert all((row==row.max()).sum()==1 for row in Z)
        i=next(j for j,u in enumerate(po) if F(err[u],mass[u])==F(m['cutoff']))
        fraction=F(m['portion'])
        assert F(9*D,10)==sum(mass[j] for j in po[:i])+fraction*mass[po[i]]
        rank=np.argsort(po)[idx]
        tables[name]=(rank,pred[idx],(i,fraction))
    if b=='Z':
        assert all(np.array_equal(x,y) for x,y in zip(tables['B7'][:2],tables['M16'][:2]))
        assert tables['B7'][2]==tables['M16'][2]
    return tables

def observed(tables,obs):
    s,l=obs%4096,obs//4096
    return {k:(r[s],(prediction[s]!=l).astype(np.int64),cut)
                for k,(r,prediction,cut) in tables.items()}

def getcut(rank,q=F(9,10)):
    a=len(rank)*q
    i=int(np.partition(rank,math.ceil(a)-1)[math.ceil(a)-1])
    part=(a-int((rank<i).sum()))/int((rank==i).sum())
    assert 0<part<=1
    return (i,part)

def weights(r,cut):
    t,f=cut
    return (r<t).astype(float)+(r==t)*float(f)

def at(r,e,cut):
    t,f=cut
    m=(r==t)
    n,k=int(m.sum()),int(e[m].sum())
    lower=int((r<t).sum())
    below=int(e[r<t].sum())
    taken=lower+n*f
    a=F(100,taken)
    val=a*(below+k*f)
    low=a*(below+max(0,n*f-(n-k)))
    high=a*(below+min(n*f,k))
    rec=dict(rank=t,portion=float(f),tie_n=n,tie_k=k,n_below=lower,k_below=below,
        yield_pct=float(100*taken/len(r)),risk_pct=float(val),tie_bounds=[float(low),float(high)])
    return rec,val

def point(z):
    r,e,nom=z
    cut=getcut(r)
    q,value=at(r,e,cut)
    assert q['yield_pct']==90
    fixed,rfix=at(r,e,nom)
    fixed.update(fraction=str(nom[1]),risk_pct_exact=str(rfix))
    q.update(fraction=str(cut[1]),risk_pct_exact=str(value))
    return dict(q90=q,model_cut=fixed,all_fail=int(e.sum()),all_pct=float(F(100*int(e.sum()),len(r))))

def decomposition(z,t):
    # Symmetric identity for the difference in error under two own masks.
    r,e,_=z; s,f,_=t
    a,b=weights(r,getcut(r)),weights(s,getcut(s))
    C=100/(.9*len(a))
    pred=C*np.dot((a+b)/2,e-f)
    select=C*np.dot(a-b,(e+f)/2)
    assert abs(pred+select-C*(np.dot(a,e)-np.dot(b,f)))<1.e-10
    common=np.minimum(a,b)
    return dict(shared_pct_of_retained=float(common.sum()/(.9*len(a))*100),
        prediction_pp=float(pred),selection_pp=float(select),
        only_D7_wrong_all=int(((e==1)&(f==0)).sum()),
        only_other_wrong_all=int(((e==0)&(f==1)).sum()),
        only_D7_wrong_shared=float(np.dot(common,e*(1-f))),
        only_other_wrong_shared=float(np.dot(common,(1-e)*f)))

def subset(z,sl):return z[0][sl],z[1][sl],z[2]
def pairpoint(rules):
    vals={k:point(v) for k,v in rules.items()}
    a=vals['D7']; b=vals['B7']
    tie1,tie2=a['q90']['tie_bounds'],b['q90']['tie_bounds']
    return dict(n=len(rules['D7'][0]),rules=vals,
      delta_quota=a['q90']['risk_pct']-b['q90']['risk_pct'],
      delta_fixed=a['model_cut']['risk_pct']-b['model_cut']['risk_pct'],
      delta_full=a['all_pct']-b['all_pct'],
      extreme_ties_pp=[tie1[0]-tie2[1],tie1[1]-tie2[0]],
      decomposition=decomposition(rules['D7'],rules['B7']))

def splits(rules,split):
    n=len(rules['D7'][0])
    ans={}
    ab={k:v for k,v in rules.items() if k in ['D7','B7']}
    for tag,edges in (('preparation',[0,split,n]),('half',[0,n//2,n]),
       ('quarters_by_preparation',[0,split//2,split,split+(n-split)//2,n])):
        ans[tag]=[pairpoint({k:subset(z,slice(a,b)) for k,z in ab.items()}) for a,b in zip(edges,edges[1:])]
    ans['transfer']=[]
    for fit,hold in ((slice(None,split),slice(split,None)),(slice(split,None),slice(None,split))):
        item={k:at(r[hold],e[hold],getcut(r[fit]))[0] for k,(r,e,_) in ab.items()}
        item['gain_pp']=item['D7']['risk_pct']-item['B7']['risk_pct']
        ans['transfer'].append(item)
    return ans

def blocks(n,split,B,strata):
    starts=[0,split,n] if strata else [0,n]
    counts=[(b-a+B-1)//B for a,b in zip(starts,starts[1:])]
    labels=np.concatenate([np.arange(b-a)//B+sum(counts[:i])
                  for i,(a,b) in enumerate(zip(starts,starts[1:]))])
    assert np.bincount(labels).sum()==n and labels.max()+1==sum(counts)
    return labels,counts

def resampling_w(labels,counts,seed,it):
    rng=np.random.default_rng(seed)
    sizes=np.bincount(labels)
    W=np.empty((it+1,len(sizes)),dtype=np.float64)
    W[0]=1
    j=0
    for m in counts:
        z=rng.multinomial(m,np.full(m,1/m),size=it)
        W[1:,j:j+m]=z
        if len(counts)>1:
            group=sizes[j:j+m]
            W[1:,j:j+m]*=(group.sum()/(z@group))[:,None]
        j+=m
    return W

def pull(W,arr,idx):
    return np.einsum('ij,ij->i',W,arr[idx])

def resampled(rule,labels,W):
    r,e,cut=rule
    h=W.shape[1]
    col=r*h+labels
    M=(int(r.max())+1)*h
    def cumulative(val):
        a=np.bincount(col,weights=val,minlength=M).reshape(-1,h)
        return np.vstack([np.zeros((1,h)),np.cumsum(a,axis=0)])
    N,E=cumulative(None),cumulative(e)
    cut_at=N.shape[0]-1
    n=W@N[-1]
    all_pct=100*(W@E[-1])/n
    a0=weights(r,cut)
    take=W@np.bincount(labels,weights=a0)
    fixed=100*(W@np.bincount(labels,weights=e*a0))/take
    quota=[];ranks=[];fracs=[]
    for j in range(0,len(W),4096):
        u=W[j:j+4096]
        goal=9*n[j:j+len(u)]
        l=np.zeros(len(u),dtype=int)
        a=np.full(len(u),cut_at,dtype=int)
        for k in range(cut_at.bit_length()):
            mid=(l+a)//2
            below=10*pull(u,N,mid)<goal
            l=np.where(below,mid,l)
            a=np.where(below,a,mid)
        assert np.all(a==l+1)
        v=pull(u,N,l)
        w=pull(u,N,a)-v
        f=(goal-10*v)/(10*w)
        assert np.min(w)>0 and np.min(f)>=-1e-9 and np.max(f)<=1+1e-9
        y=pull(u,E,l)
        quota.append(1000*(y+f*(pull(u,E,a)-y))/goal)
        ranks.append(l)
        fracs.append(f)
    Q=np.concatenate(quota)
    z=point(rule)
    assert max(abs(Q[0]-z['q90']['risk_pct']),abs(fixed[0]-z['model_cut']['risk_pct']),
               abs(all_pct[0]-z['all_pct']))<1e-9
    return dict(q=Q,all=all_pct,fixed=fixed,ret=100*take/n,
                t=np.concatenate(ranks),f=np.concatenate(fracs))

def intersection(rules,labels,W,V):
    # Use a common uniform number for shot-level ties. The probability
    # of joint acceptance is min(a_D,a_B) within each replicate.
    s,e,_=rules['D7']
    t,f,_=rules['B7']
    u,v=V['D7'],V['B7']
    m=W.shape[1]
    h=128
    assert max(max(s),max(t))<h
    def table(vals):
        v=np.bincount((s*h+t)*m+labels,weights=vals,minlength=m*h*h)
        v=v.reshape(h,h,m)
        return np.pad(v.cumsum(axis=0).cumsum(axis=1),((1,0),(1,0),(0,0)))
    def common(vals):
        a=table(vals)
        out=[]
        for j in range(0,len(W),4096):
            sl=slice(j,j+4096)
            x,y=u['t'][sl],v['t'][sl]
            c,d=u['f'][sl],v['f'][sl]
            def get(i,k):
                return np.einsum('ij,ij->i',W[sl],a[x+i,y+k])
            z=get(0,0)
            s1=get(1,0)-z
            s2=get(0,1)-z
            both=get(1,1)-z-s1-s2
            out.append(z+c*s1+d*s2+np.minimum(c,d)*both)
        return np.concatenate(out)
    w,z=common(None),common(e-f)
    n=W@np.bincount(labels)
    assert min(w)>0 and max(w/(.9*n))<1+1e-10
    return 100*z/w,100*z/(.9*n),100*w/(.9*n)

def interval(draw):
    z=float(draw[0])
    p=draw[1:]
    lo,a,b,hi=np.quantile(p,[.0125,.025,.975,.9875])
    return dict(estimate=z,ordinary95=[float(a),float(b)],
        adjusted2=[float(lo),float(hi)],reflected2=[2*z-float(hi),2*z-float(lo)],
        bias=float(p.mean()-z),sd=float(np.std(p,ddof=1)))

def bootstrap(b,rules,split,B,strata):
    n=len(rules['D7'][0])
    labels,counts=blocks(n,split,B,strata)
    seed=761201+int(b=='Z')+B+1000000*int(strata)
    it=100000 if B==1000 else 20000
    W=resampling_w(labels,counts,seed,it)
    if strata:assert np.max(abs(W@np.bincount(labels)-n))<1e-7
    names=['D7','B7','B6','F12'] if not strata else ['D7','B7']
    V={k:resampled(rules[k],labels,W) for k in names}
    D,A=V['D7'],V['B7']
    stats=dict(seed=seed,replicates=it,blocks=counts,
        quota=interval(D['q']-A['q']),nominal=interval(D['fixed']-A['fixed']),
        nominal_yield_gap=interval(D['ret']-A['ret']),all=interval(D['all']-A['all']))
    if not strata:
        stats['Dminus6']=interval(D['q']-V['B6']['q'])
        stats['Bminus12']=interval(A['q']-V['F12']['q'])
        c,z,s=intersection(rules,labels,W,V)
        direct_samples(rules,labels,W,V,c,z,s)
        stats['overlap']=dict(conditional=interval(c),share_of_retained=interval(s),
             common_pp=interval(z),exclusive_pp=interval(D['q']-A['q']-z))
        # Estimate stability when any one complete or partial block is left out.
        L=1-np.eye(W.shape[1])
        cuts=[resampled(rules[k],labels,np.vstack([np.ones(len(L)),L]))['q'][1:]
              for k in ['D7','B7']]
        stats['leave_one_out']=[float(min(cuts[0]-cuts[1])),float(max(cuts[0]-cuts[1]))]
    return stats

def histogram(z):
    s,e,_=z
    n=np.bincount(s)
    k=np.bincount(s,weights=e).astype(np.int64)
    return n[n>0],k[n>0]

def curve(h):
    n,k=h
    assert np.all((k>=0)&(k<=n)) and np.all(n>0)
    return np.r_[0,10*n.cumsum()],np.r_[0,10*k.cumsum()]

def row(x,cum,paid):
    # x is 10 times the accepted count. The empirical conditional
    # error is num / (x * count), with a fractional boundary atom.
    j=cum.searchsorted(x,side='left')
    count=(cum[j]-cum[j-1])//10
    failures=(paid[j]-paid[j-1])//10
    num=paid[j-1]*count+(x-cum[j-1])*failures
    return num,count

def gain_curve(a,b):
    # Curves are not assumed to be convex on experimental observations.
    # Use breakpoints from BOTH policies. Conditional risk is affine
    # in reciprocal retained mass between consecutive breakpoints.
    m=a[0][-1]
    assert m==b[0][-1] and m<=900000
    left=m*9//10
    x=np.union1d(np.r_[left,a[0][a[0]>left]],b[0][b[0]>=left])
    # Even 100*m*(m/10)^2 <= 7.29e17 fits int64.
    n1,t1=row(x,*a)
    n2,t2=row(x,*b)
    num=100*(n1*t2-n2*t1)
    den=x*t1*t2
    assert min(den)>0
    f=[F(int(v),int(u)) for v,u in zip(num,den,strict=True)]
    val,i=min((v,j)for j,v in enumerate(f))
    return val,int(x[i]),f[0],f[-1]

def gains(a,b):
    low,x,r0,r1=gain_curve(curve(histogram(a)),curve(histogram(b)))
    return dict(min_pp=float(low),minimum_exact=str(low),minimum_yield_pct=10*x/len(a[0]),
             q90_pp=float(r0),all_pp=float(r1))

def census(b,J,D,obs,rules):
    cs=kunlun_model.columns(b)
    kernels,refine,L,geom=kunlun_model.geo(b,cs)
    assert geom['kernels_sha256']==model_data[b]['geometry']['kernels_sha256']
    candidates=sorted(set(kernels)|set(refine))
    candset=set(kernels)
    # Integer floor intervals from the decoder model. The count tables play no part in
    # choosing the model modal label or ordering the nominal posterior risks.
    lower=(J>>(D.bit_length()-1-62)).astype(np.int64)
    tally=np.bincount(obs,minlength=262144).reshape(64,4096).T.copy()
    nsy=tally.sum(axis=1)
    ids=np.arange(4096)
    scores=[]
    refcurve=curve(histogram(rules['B7']))
    sixcurve=curve(histogram(rules['B6']))
    extra=[]
    if b=='X':
        # For each common deletion, compare the best distance-three rule
        # with the worst extension. Keep the model decisions unchanged.
        window=5000
        best_left=np.full(len(obs)-window+1,len(obs),np.int32)
        worst_left=np.zeros_like(best_left)
        syndrome,truth=obs&4095,obs>>12
        target=int(rules['D7'][1].sum())
    for start in range(0,len(candidates),16):
        group=candidates[start:start+16]
        h=len(group)
        piv=np.asarray([sum(1<<(x.bit_length()-1) for x in K) for K in group])
        reps=np.where((piv[:,None]&ids)==0)[1].reshape(h,128)
        indices=reps[:,:,None]^np.array([kunlun_model.span(K) for K in group],dtype=np.int32)[:,None]
        joint=np.zeros((h,128,64),dtype=np.int64)
        for i in range(32):joint+=lower[indices[:,:,i]]
        weight=joint.sum(axis=2)
        assert np.all(weight.sum(axis=1)==kunlun_model.D0-model_data[b]['screen']['deficit'])
        lab=joint.argmax(axis=2)
        winner=joint.max(axis=2)
        joint[np.arange(h)[:,None],np.arange(128)[None,:],lab]=-1
        assert (winner-joint.max(axis=2)).min()>32
        err=weight-winner
        order=np.argsort(err/weight,axis=1)
        w=np.take_along_axis(weight,order,axis=1).tolist()
        e=np.take_along_axis(err,order,axis=1).tolist()
        for a,v in zip(e,w):
            assert all((a[i]+2048)*(v[i+1]+2048)<a[i+1]*(v[i]+2048) for i in range(127))
        n=nsy[indices].sum(axis=2)
        fail=n-tally[indices,lab[:,:,None]].sum(axis=2)
        assert np.all(n.sum(axis=1)==len(obs))
        if b=='X':
            pred=np.empty((h,4096),np.uint8)
            pred[np.arange(h)[:,None,None],indices]=lab[:,:,None]
            for kernel,func,count in zip(group,pred,fail.sum(axis=1)):
                # Removing a window can save at most 'window' errors.
                if kernel not in refine and count>target+window:
                    continue
                cs=np.empty(len(obs)+1,np.int32)
                cs[0]=0
                np.cumsum(func[syndrome]!=truth,dtype=np.int32,out=cs[1:])
                assert cs[-1]==count
                left=cs[-1]-(cs[window:]-cs[:-window])
                if kernel in candset:np.minimum(best_left,left,out=best_left)
                if kernel in refine:np.maximum(worst_left,left,out=worst_left)
        ns=np.take_along_axis(n,order,axis=1)
        ks=np.take_along_axis(fail,order,axis=1)
        for K,tot,y in zip(group,ns,ks):
            c=curve((tot[tot>0],y[tot>0]))
            lo,x,delta,end=gain_curve(c,refcurve)
            if K in candset:
                if b=='X':
                    m6,x6,_,_=gain_curve(c,sixcurve)
                else:m6=x6=None
                scores.append((delta,K,lo,x,end,m6,x6))
            if K in refine:extra.append((delta,refine[K],lo,x,end))
    scores.sort()
    best=tuple(model_data[b]['distance3']['kernel'])
    assert len(scores)==len(kernels) and len(extra)==63
    assert scores[0][0]<scores[1][0] and scores[0][1]==best
    ref90=F(point(rules['B7'])['q90']['risk_pct_exact'])
    assert scores[0][0]+ref90==F(point(rules['D7'])['q90']['risk_pct_exact'])
    tied=sorted((z[0]+ref90,z[1]) for z in scores)
    signature=sha256(json.dumps([[list(k),str(r)]for r,k in sorted(tied,key=lambda t:t[1])],
                     separators=(',',':')).encode()).hexdigest()
    answer=dict(n=len(scores),first=list(scores[0][1]),second=list(scores[1][1]),
           first_pct=float(tied[0][0]),second_pct=float(tied[1][0]),risk_digest=signature,
           below_or_equal_B7=sum(a<=0 for a,*_ in scores),
           better_refinements=sorted(i for d,i,*_ in extra if d<scores[0][0]),
           at_full_minimum_delta_pp=float(min(s[4]for s in scores)))
    def errors(row):
        total=row[4]*len(obs)/100
        assert total.denominator==1
        return int(rules['B7'][1].sum())+int(total)
    d_min=min(map(errors,scores))
    worst=max(map(errors,extra))
    family=dict(best_distance_three=d_min,worst_extension=worst,
                shared_kernels=len(candset.intersection(refine)),
                better_at_full=sum(errors(item)<d_min for item in extra))
    assert d_min==int(rules['D7'][1].sum())
    assert family['shared_kernels']==(0 if b=='X' else 8)
    assert family['better_at_full']==(63 if b=='X' else 18)
    if b=='X':
        family.update(window=window,min_gap_after_deletion=int((best_left-worst_left).min()))
        assert (worst,d_min,family['min_gap_after_deletion'])==(24363,26190,1677)
    answer['family']=family
    for key,i in [('B7',2)]+([('B6',5)] if b=='X' else []):
        r=min(scores,key=lambda s:s[i])
        answer['curve_vs_'+key]=dict(minimum_pp=float(r[i]),minimum_exact=str(r[i]),kernel=r[1],
              q_pct=10*r[i+1]/len(obs),nonpositive_count=sum(s[i]<=0 for s in scores))
    return answer

def shared_checks(rules):
    r,e,_=rules['D7']
    s,g,_=rules['B7']
    ct,cv=getcut(r),getcut(s)
    a,c=weights(r,ct),weights(s,cv)
    out={}
    for name,w in [('common_uniform',np.minimum(a,c)),('independent',a*c),
                   ('strict',((r<ct[0])&(s<cv[0])).astype(float))]:
        den=float(w.sum())
        x=float(np.dot(w,e*(1-g)))
        y=float(np.dot(w,(1-e)*g))
        out[name]=dict(mass=den,D_only_wrong=x,B_only_wrong=y,
                       risk_D_pct=float(100*np.dot(w,e)/den),risk_B_pct=float(100*np.dot(w,g)/den),
                       diff_pp=100*(x-y)/den)
    return out

def direct_samples(rules,labels,W,V,c,z,s):
    # Expand selected paired draws into individual rows, independently of
    # the block histograms. These tests include repeated and partial blocks.
    for j in [1,2,3,len(W)//2,len(W)-1]:
        ids=np.repeat(np.arange(len(labels)),W[j,labels].astype(int))
        n=len(ids)
        raw_weights={}
        for name in V:
            r,e,cut=subset(rules[name],ids)
            w=weights(r,getcut(r))
            a=weights(r,cut)
            raw_weights[name]=w
            assert abs(w.sum()-.9*n)<1e-8
            for key,q in [('q',np.dot(w,e)/w.sum()),('all',e.mean()),('fixed',np.dot(a,e)/a.sum())]:
                assert abs(100*q-V[name][key][j])<1e-9
        common=np.minimum(raw_weights['D7'],raw_weights['B7'])
        diff=rules['D7'][1][ids]-rules['B7'][1][ids]
        assert abs(c[j]-100*np.dot(common,diff)/common.sum())<1e-9
        assert abs(z[j]-100*np.dot(common,diff)/(.9*n))<1e-9
        assert abs(s[j]-100*common.sum()/(.9*n))<1e-9

def analyze(b):
    J,D=kunlun_model.raw_law(kunlun_model.columns(b))
    instruments=decode_table(b,J,D)
    obs=raw(b)
    split=sources[b]['groups'][0]
    rules=observed(instruments,obs)
    result=pairpoint(rules)
    result['partitions']=splits(rules,split)
    result['shared']=shared_checks(rules)
    result['B7_comparison']=gains(rules['D7'],rules['B7'])
    result['resampling']={}
    for B in (1000,5000):
        for prior in (False,True):
            key=str(B)+('_stratified' if prior else '')
            res=bootstrap(b,rules,split,B,prior)
            if not prior:
                assert abs(res['overlap']['conditional']['estimate']-result['shared']['common_uniform']['diff_pp'])<1e-9
            result['resampling'][key]=res
    print(b,len(obs),'rows. D7 minus B7 (pp)',result['delta_quota'],flush=True)
    result['census']=census(b,J,D,obs,rules)
    print(b,result['census']['n'],'distance-three kernels. Minimum gain (pp)',
          result['census']['curve_vs_B7']['minimum_pp'],flush=True)
    return result

def tidy(x):
    if isinstance(x,dict):return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [tidy(v) for v in x]
    if isinstance(x,(float,np.floating)):return round(float(x),10)
    if isinstance(x,np.integer):return int(x)
    return x

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',type=Path)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    f=['kunlun_model.py','kunlun_model.json','inputs.json','prepare.py','record_risk.py','sources.json','X.bin','Z.bin']
    report=dict(sha256={name:sha(here/name) for name in f},
       measure='Percentage points, D7 minus B7 at own 90% retention unless indicated.',
       interval='Paired percentiles. adjusted2 uses .0125 and .9875 per basis for a given comparison.',
       scope='Retrospective. Intervals condition on the policies and do not cover the full search.')
    for b in 'XZ':
        report[b]=analyze(b)
    content=(json.dumps(tidy(report),sort_keys=True,indent=1,allow_nan=False)+'\n').encode('ascii')
    if args.output:
        with args.output.open('xb') as fd:fd.write(content)
    if args.check:
        assert args.check.read_bytes()==content
    print('SHA-256',sha256(content).hexdigest())

if __name__=='__main__':main()
