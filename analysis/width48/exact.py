"""Exact adversarial checks of the walk, observation and random-position identity."""
from collections import defaultdict
from functools import lru_cache
from bridge import *
def exact(edges,nums,den,cap,T):
    E=len(edges);N=1<<E
    gr=defaultdict(list)
    for e,(a,b) in enumerate(edges):
        gr[max(-1,a)].append(e);gr[b].append(e)
    def to(v,e):
        a,b=edges[e]
        return max(-1,a) if v==b else b
    marks=sum(1<<i for i,x in enumerate(edges) if x[0]==-2)
    def lab(x):return (x&marks).bit_count()%2
    def syn(x):return tuple(sum(x>>e&1 for e in gr[v])%2 for v in sorted(gr) if v!=-1)
    def w(x,e):return den-nums[e] if (x>>e)&1 else nums[e]
    def W(x):return sum(w(x,e) for e in gr[-1])
    pi=[F(math.prod(den-w(x,e) for e in range(E)),den**E) for x in range(N)]
    assert sum(pi)==1
    @lru_cache(None)
    def scattering(x,v,inc):
        ring=[]
        for e in gr[v]:ring.extend([e]*w(x,e))
        ring=[e for e in ring for _ in (0,1)]
        d=defaultdict(int)
        for k,a in enumerate(ring):
            if a==inc:d[ring[(k+len(ring)//2)%len(ring)]]+=1
        return {b:F(val,2*w(x,inc)) for b,val in d.items()}
    good=[];unadjusted=[]
    for x in range(N):
        q=defaultdict(F)
        def step(state,v,e,r,weight):
            state^=1<<e;v=to(v,e)
            if v==-1:q[state]+=weight
            elif r==1:q[x]+=weight
            else:
                for j,p in scattering(state,v,e).items():step(state,v,j,r-1,weight*p)
        for e in gr[-1]:step(x,-1,e,cap,F(w(x,e),W(x)))
        assert sum(q.values())==1
        a=defaultdict(F)
        for u,p in q.items():
            assert syn(u)==syn(x)
            mass=p*min(1,F(W(x),W(u)))
            a[u]+=mass;a[x]+=p-mass
        assert sum(a.values())==1
        good.append(dict(a));unadjusted.append(dict(q))
    def flow(mat):
        return max(abs(pi[x]*p-pi[y]*mat[y].get(x,0)) for x,row in enumerate(mat) for y,p in row.items())
    def tv(mat):
        v=[-i for i in pi]
        for x,row in enumerate(mat):
            for y,p in row.items():v[y]+=pi[x]*p
        return sum(abs(i) for i in v)/2
    assert flow(good)==tv(good)==0
    assert tv(unadjusted)>0
    cond=defaultdict(lambda:[F(0),F(0)])
    for x in range(N):cond[syn(x)][lab(x)]+=pi[x]
    best=sum(min(p) for p in cond.values())
    pred=[int(cond[syn(x)][0]<cond[syn(x)][1]) for x in range(N)]
    f=[int(lab(x)!=pred[x]) for x in range(N)]
    @lru_cache(None)
    def counts(x,t):
        if t==1:return {f[x]:F(1)}
        out=defaultdict(F)
        for y,q in good[x].items():
            for k,b in counts(y,t-1).items():out[k+f[x]]+=b*q
        return out
    lower=sum(pi[x]*q*F(min(k,T-k),T) for x in range(N) for k,q in counts(x,T).items())
    byj=[]
    for j in range(T):
        val=F(0)
        for x in range(N):
            if not f[x]:continue
            for a,q in counts(x,j+1).items():
                for b,r in counts(x,T-j).items():
                    k=a+b-1
                    val+=pi[x]*q*r*min(1,F(T-k,k))
        byj.append(val)
    assert 0<lower==sum(byj)/T<=best
    assert len(set(byj))>1
    # Compare a native conditional transition for every state. Exact tests above
    # use a complete integer ring and no call to the native kernel.
    uv=np.array(edges,np.int32)
    p=np.array([j*(S//den) for j in nums],np.uint64)
    x=np.arange(N)
    x=np.repeat(np.uint8((x[:,None]>>np.arange(E))&1),4096,axis=0)
    g=np.random.default_rng(400000+T)
    ret,st,ends=halfpath(uv,p,x,g.bit_generator.random_raw(len(x)),np.full(len(x),2,np.int32),cap,6)
    assert np.all(ret==record(uv,x)[:,-2].astype(int)+record(uv,ends)[:,-2])
    end=(ends.astype(np.int32)@(1<<np.arange(E))).reshape(N,-1)
    delta=0.
    for i in range(N):
        emp=np.bincount(end[i],minlength=N)/end.shape[1]
        theory=np.array([float(good[i].get(j,0)) for j in range(N)])
        assert not np.any(emp[theory==0])
        delta=max(delta,float(np.max(np.abs(theory-emp))))
    assert delta<.047
    return dict(edges=edges,counts=nums,den=den,T=T,cap=cap,states=N,syndromes=len(cond),
         bayes=str(best),lower_num=str(lower.numerator),lower_den=str(lower.denominator),
         lower=float(lower),detailed_balance_error=0,unadjusted_tv=float(tv(unadjusted)),
         fixed_position_range=[float(min(byj)),float(max(byj))],flip_positions_equal=byj==byj[::-1],
         native_max_difference=delta,native_transitions=len(x))
if __name__=='__main__':
    runs=[exact([(-2,0),(-1,1),(0,1)],[1,2,3],8,5,4),
          exact([(-2,0),(-1,1),(0,1),(0,2),(1,2),(-1,2)],[1,3,4,2,5,3],16,7,5),
          exact([(-2,0),(-2,2),(-1,3),(0,1),(1,2),(2,3),(1,3)],[3,5,2,4,1,5,2],16,6,4)]
    for z in runs:print({k:z[k] for k in ['states','bayes','lower','detailed_balance_error','unadjusted_tv','fixed_position_range','native_max_difference']})
    (H/'exact.json').write_text(json.dumps(runs,indent=2)+'\n')
