"""Reproduce the seven-bit Kunlun retention analysis of Sec. S6.

Keep both model-selected maps and predictions fixed. Reconstruct paired
counts, the first disagreement on shared shots and the full-yield control.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import accumulate
from functools import cmp_to_key
from collections import Counter
from pathlib import Path
import json
import numpy as np

SEED = 27122026
NBOOT = 20000
Q90 = F(9, 10)
Q30 = F(3, 10)

def digest(x):
    return sha256(x).hexdigest()

def scalar(z):
    return round(float(z), 10)

def encode(rows, s):
    return sum(((r & s).bit_count() % 2) << j for j, r in enumerate(rows))

def span(rows):
    a = {0}
    for r in rows:
        a |= {i ^ r for i in a}
    return a

HERE = Path(__file__).resolve().parent
DATA = HERE / "inputs.json"
PREPARATIONS = HERE / "sources.json"
REFERENCE = HERE / "kunlun_retention.json"

def load(b):
    model = json.loads((HERE / "kunlun_model.json").read_text("utf8"))[b]
    ref = json.loads((HERE / "record_risk.json").read_text("utf8"))[b]
    cols = [(sum(1 << i for i in d), l, F.from_float(float.fromhex(p)))
            for d,l,p,_ in json.loads(DATA.read_bytes())[b]]
    meta = json.loads(PREPARATIONS.read_bytes())[b]
    assert len(cols)==meta["columns"]==78 and meta["nd"]==12
    x = HERE / (b+".bin")
    assert digest(x.read_bytes())==meta["joint_rows_sha256"]
    rows = np.fromfile(x, dtype="<u4").astype(np.int64)
    n0, n1 = meta["groups"]
    assert len(rows)==n0+n1 and 0<=rows.min()<=rows.max()<2**18
    return cols, model, rows, n0, ref

def policy(cols, rec):
    # Independent integer forward sum over all nominal error histories.
    mapping = rec["encode"]
    assert len(span(mapping)) == 128
    projection = [encode(mapping, s) for s in range(4096)]
    assert {s for s, v in enumerate(projection) if v == 0} == span(rec["kernel"])
    law = [1] + [0] * (128*64-1)
    den = 1
    for s, l, p in cols:
        a, t = p.numerator, p.denominator
        assert 0 < a < t
        den *= t
        shift = projection[s]*64 + l
        law = [(t-a)*x + a*law[i ^ shift] for i, x in enumerate(law)]
    assert sum(law) == den and min(law) > 0
    joint = [law[j:j+64] for j in range(0, len(law), 64)]
    mass = list(map(sum, joint))
    word = []
    err = []
    for i, v in enumerate(joint):
        top = max(v)
        assert v.count(top) == 1
        word.append(v.index(top))
        err.append(mass[i] - top)
    def comp(i, j):
        return err[i]*mass[j] - err[j]*mass[i]
    order = sorted(range(128), key=cmp_to_key(comp))
    assert all(comp(i,j) < 0 for i,j in zip(order, order[1:]))
    assert order == rec["order"] and word == rec["logical"]
    inv = {j:i for i,j in enumerate(order)}
    return dict(enc=mapping, rank=np.array([inv[i] for i in projection]),
                pred=np.array([word[i] for i in order]), codes=order,
                mass=[mass[i] for i in order], error=[err[i] for i in order], den=den)

def design(b):
    cols, model, rows, split, ref = load(b)
    d, t = [policy(cols, model[k]) for k in ("distance3","extra")]
    common = span(d["enc"]) & span(t["enc"])
    dim = len(common).bit_length()-1
    assert 1 << dim == len(common)
    keys = 128*d['rank'] + t['rank']
    cells = np.unique(keys)
    assert len(cells) == (1 << (14-dim))
    assert set(keys[rows%4096]) == set(cells)
    x, y = cells//128, cells%128
    assert np.all(np.bincount(x)==(1 << (7-dim)))
    assert np.all(np.bincount(y)==(1 << (7-dim)))
    slot = np.searchsorted(cells, keys[rows%4096])
    l = rows>>12
    u, v = d['pred'][x], t['pred'][y]
    ed = (u[slot]!=l).astype(np.int64)
    eb = (v[slot]!=l).astype(np.int64)
    return dict(b=b, n=len(rows), rows=rows, split=split, ref=ref, dimension=dim,
                D=d, B=t, x=x, y=y, u=u, v=v, slot=slot, ed=ed, eb=eb, cols=cols)

def counts(c, sl=slice(None)):
    n = len(c["x"])
    i = c["slot"][sl]
    a, b = c["ed"][sl], c["eb"][sl]
    return np.array([np.bincount(i, minlength=n),
                     np.bincount(i[a!=0], minlength=n),
                     np.bincount(i[b!=0], minlength=n),
                     np.bincount(i[(a==1)&(b==0)], minlength=n),
                     np.bincount(i[(a==0)&(b==1)], minlength=n)])

def at(c, h, target="shared"):
    N = int(sum(h[0]))
    assert N > 0
    idx = [i for i in range(len(c["x"])) if h[0,i] and c["u"][i]!=c["v"][i]]
    x, y = c['x'],c['y']
    def totals(w):
        xsum = [0]*128
        for i,n in zip(w,h[0]):
            xsum[i] += int(n)
        return list(accumulate(xsum,initial=0))
    D, B = totals(x), totals(y)
    S = [list(accumulate(c[k]["mass"], initial=0)) for k in ['D','B']]
    T = S[0][-1]
    assert S[1][-1] == T
    op = max if target == "shared" else min
    def onset(A,B,den,L):
        z = min(op(A[x[i]], B[y[i]]) for i in L)
        args = [i for i in L if op(A[x[i]], B[y[i]])==z]
        info = []
        for j in args:
            a,b = int(x[j]),int(y[j])
            info.append(dict(rank0=[a,b], message=[c["D"]["codes"][a],c["B"]["codes"][b]],
                             predictions=[int(c["u"][j]),int(c["v"][j])],
                             counts=h[:,j].tolist(), mass_before=[scalar(100*F(A[a],den)), scalar(100*F(B[b],den))]))
        return dict(q_pct=scalar(100*F(z,den)), fraction=str(F(z,den)), start=z if den==N else None, first=info)
    return dict(emp=onset(D,B,N,idx), nominal=onset(*S,T,np.flatnonzero(c["u"]!=c["v"]))),D,B

def coverage(c, h, target, tie="common"):
    # h is a count table aggregated by compatible pair. Entries may be large
    # integers when the reference law replaces the empirical counts.
    n, ed, eb = h[:3]
    total = sum(map(int, n))
    def accept(ranks):
        size = [0]*128
        for r,w in zip(ranks,n):
            size[r] += int(w)
        left = F(target)*total
        ret = [0]*128
        for i,m in enumerate(size):
            if left<=0:
                break
            if m:
                ret[i] = 1 if left>=m else left/m
                left -= m
        return [ret[t] for t in ranks]
    a,b = accept(c['x']),accept(c['y'])
    if tie == "common":
        joint = [min(i,j) for i,j in zip(a,b)]
    elif tie == "independent":
        joint = [i*j for i,j in zip(a,b)]
    elif tie == "opposite":
        joint = [max(0,i+j-1) for i,j in zip(a,b)]
    else:
        raise ValueError(tie)
    def dot(p,x):
        return sum(v*int(y) for v,y in zip(p,x))
    W = total*F(target)
    assert dot(a,n)==dot(b,n)==W
    both = dot(joint,n)
    # Error masses under either filter, retaining predictions from either rule.
    dd, db = dot(a,ed), dot(a,eb)
    bd, bb = dot(b,ed), dot(b,eb)
    onboth = dot(joint,ed)-dot(joint,eb)
    prediction = F(dd-db+bd-bb,2)
    selection = F(dd-bd+db-bb,2)
    assert prediction+selection==dd-bb
    return dict(D=100*dd/W, B=100*bb/W, gain=100*(dd-bb)/W,
                share=100*both/W, onshared=100*F(onboth,both) if both else None,
                common_pp=100*onboth/W, exclusive_pp=100*(dd-bb-onboth)/W,
                use_D_filter=100*(dd-db)/W, use_B_filter=100*(bd-bb)/W,
                avg_prediction=100*prediction/W, avg_selection=100*selection/W)

def decimal(row):
    return {k: (scalar(x) if x is not None else None) for k,x in row.items()}

def knots(c, h, lo=Q30):
    # On each interval the two cutoff probabilities are affine in yield.
    # Under common randomization their minimum can add one further knot.
    _, d, b = at(c,h)
    n = int(h[0].sum())
    ys = set(d+b)
    out = {F(i,n) for i in ys if i>=lo*n} | {lo,Q90}
    for x,y in zip(c["x"],c["y"]):
        t,r = d[x+1]-d[x], b[y+1]-b[y]
        if t==r:
            continue
        root = F(r*d[x]-t*b[y],r-t)
        if max(d[x],b[y])<root<min(d[x+1],b[y+1]) and root>=lo*n:
            out.add(root/n)
    return sorted(out)

def extrema(rows, name, lo):
    v = sorted((p[name],q) for q,p in rows.items() if q>=lo)
    return [[scalar(u),scalar(100*q)] for u,q in (v[0],v[-1])]

def empirical(c):
    h = counts(c)
    shared=at(c,h)[0]
    union=at(c,h,"either")[0]
    qs = knots(c,h)
    curve = {q:coverage(c,h,q) for q in qs}
    assert all(u["share"] > 0 for u in curve.values())
    assert min(p['gain'] for q,p in curve.items() if q>=Q90)==F(c["ref"]["B7_comparison"]["minimum_exact"])
    assert abs(float(curve[Q90]["onshared"])-c['ref']['shared']['common_uniform']['diff_pp'])<1e-8
    star=F(shared['emp']['fraction'])
    assert star in curve and all(p['onshared']==0 for q,p in curve.items() if q<=star)
    if c["b"]=="X":
        assert all(r['onshared']>0 for q,r in curve.items() if q>star)
        assert all(r['gain']>0 for r in curve.values())
    qtab = [F(i,10) for i in range(3,11)]+[F(55,100),star]
    names=('gain','onshared','common_pp','avg_prediction','avg_selection','use_D_filter','use_B_filter')
    return dict(N=c['n'],dim=c['dimension'],support=len(c['x']),
                pairs_differ=int((c['u']!=c['v']).sum()),onset=shared,union=union,
                knots=len(qs), extrema={str(int(100*lo)):{k:extrema(curve,k,lo)for k in names} for lo in [Q30,Q90]},
                at_yield={str(scalar(100*q)):decimal(coverage(c,h,q)) for q in qtab},
                ties={k:decimal(coverage(c,h,Q90,k))for k in ['common','independent','opposite']},
                signs={k:sum(cu[k]<0 for cu in curve.values())for k in names})

def first_pair(c,h):
    el=at(c,h)[0]["emp"]
    assert len(el['first'])==1
    a,b=el["first"][0]['rank0']
    return int(np.flatnonzero((c['x']==a)&(c['y']==b))[0])

def model_joint(c):
    # The paired record has rank 14-dim(U intersection V). Build a basis of
    # the joint image and do exact XOR convolution in these coordinates.
    keys=128*c["D"]["rank"]+c["B"]["rank"]
    d,t=c["D"]["enc"],c["B"]["enc"]
    labels=[(encode(d,x)<<7)|encode(t,x) for x in range(4096)]
    linear={0:0}
    for i in range(12):
        col=labels[1<<i]
        if col not in linear:
            k=len(linear)
            linear.update({j^col:v+k for j,v in linear.items()})
    assert len(linear)==len(c["x"])
    cell=np.searchsorted(128*c["x"]+c["y"],keys)
    code=np.array([linear[j] for j in labels])
    inv=np.zeros(len(linear),dtype=int)
    inv[cell]=code
    assert np.array_equal(inv[cell],code)
    law=[1]+[0]*(64*len(linear)-1)
    den=1
    # Shortest-weight check by a separate integer recurrence.
    inf=999
    dist=[0]+[inf]*(len(law)-1)
    for s,l,p in c["cols"]:
        r,u=p.numerator,p.denominator
        den*=u
        k=int(code[s])*64+l
        law=[(u-r)*x+r*law[i^k] for i,x in enumerate(law)]
        dist=[min(x,1+dist[i^k]) for i,x in enumerate(dist)]
    assert sum(law)==den and min(law)>0
    n=[];ed=[];eb=[]
    for i,u,v in zip(inv,c["u"],c["v"]):
        block=law[i*64:(i+1)*64]
        m=sum(block)
        n.append(m);ed.append(m-block[u]);eb.append(m-block[v])
    h=(n,ed,eb)
    for rule,idx,err in [('D',c['x'],ed),('B',c['y'],eb)]:
        w=[0]*128;lost=[0]*128
        for j,r,g in zip(idx,n,err):
            w[j]+=r;lost[j]+=g
        assert w==c[rule]["mass"] and lost==c[rule]['error']
    f=first_pair(c,counts(c))
    i=inv[f]
    v=law[i*64:(i+1)*64]
    dmin=dist[i*64:(i+1)*64]
    u,b=int(c["u"][f]),int(c["v"][f])
    assert dmin[b]==min(dmin) and dmin[u]>dmin[b]
    return dict(scores={str(q):decimal(coverage(c,h,F(q,100))) for q in (30,50,60,75,90,100)},
        first=dict(D=u,B=b,minimum=min(dmin),D_weight=dmin[u],B_weight=dmin[b],
                   best_joint_word=v.index(max(v)), mass_pct=scalar(100*F(n[f],den)),
                   D_correct_pct=scalar(100*F(v[u],n[f])), B_correct_pct=scalar(100*F(v[b],n[f]))))

def collapsed(c, h):
    # Axis zero indexes bootstrap replicas. Each cell is a joint pair.
    x, y = c["x"], c["y"]
    base = np.arange(len(h))[:,None]
    def acc(r, v):
        out = np.zeros((len(h),129),dtype="int64")
        np.add.at(out, (base, r+1), v)
        return out.cumsum(1)
    n, de, be = (h[:,k,:] for k in range(3))
    U,V=acc(x,n),acc(y,n)
    N=U[:,-1:]
    assert np.array_equal(V[:,-1:],N)
    def prefix(vec):
        a=np.zeros((len(h),129,129),dtype="int64")
        a[:,x+1,y+1]=vec
        a.cumsum(2,out=a)
        a.cumsum(1,out=a)
        return a
    # Extra knots exist only if the two fractional ranks are active together.
    low1,low2=U[:,x],V[:,y]
    dx=U[:,x+1]-low1
    dy=V[:,y+1]-low2
    cr=(low1*dy-low2*dx)/np.where(dx==dy,1,dy-dx)
    valid=(dx!=dy)&(cr>np.maximum(low1,low2))&(cr<np.minimum(low1+dx,low2+dy))&(cr>=.3*N)
    cnt=valid.sum(1)
    cross=np.ones((len(h),cnt.max()))
    if valid.any():
        i,j=np.nonzero(valid)
        cross[i,valid.cumsum(1)[i,j]-1]=cr[i,j]/N[i,0]
    kk=np.concatenate((U/N,V/N,cross),axis=1)
    kk[kk<0.3]=0.3
    # Only pairs present in the replicate can witness a disagreement.
    onset=np.min(np.where((n>0)&(c["u"]!=c["v"]),np.maximum(low1,low2),N),axis=1)/N[:,0]
    return dict(N=N, U=U, V=V, DE=acc(x,de), BE=acc(y,be), DB=acc(x,be),
                BD=acc(y,de), S=prefix(de-be), M=prefix(n), knots=kk, onset=100*onset)

def metrics(tab, q, detailed=False):
    take = tab['N'] * q
    ix = np.arange(len(take))[:,None]
    if len(tab['N'])==1:
        ix=np.zeros_like(ix)
    def cut(t):
        # Left limit at a knot, including its full final atom.
        if len(t)==1:
            j=np.searchsorted(t[0],take,side="left")-1
        else:
            r=np.arange(len(t))[:,None]
            jump=int(t[:,-1].max())+1
            j=np.searchsorted((r*jump+t).ravel(),take+r*jump,side='left')-1-129*r
        j=np.clip(j,0,127)
        left=t[ix,j]
        return j, np.clip((take-left)/np.maximum(1,t[ix,j+1]-left),0,1)
    i,a=cut(tab['U'])
    j,b=cut(tab['V'])
    def interp(t,i,a):
        return t[ix,i]+a*(t[ix,i+1]-t[ix,i])
    def shared(p):
        s=p[ix,i,j]
        u=p[ix,i+1,j]-s
        v=p[ix,i,j+1]-s
        k=p[ix,i+1,j+1]-s-u-v
        return s+a*u+b*v+np.minimum(a,b)*k
    de=interp(tab["DE"],i,a)
    be=interp(tab["BE"],j,b)
    change=shared(tab["S"])
    all_gain=100*(de-be)/take
    cc=100*change/take
    if not detailed:
        return all_gain,cc
    csum=shared(tab["M"])
    assert np.all(csum>0)
    data1=100*(de-interp(tab["DB"],i,a))/take
    data2=100*(interp(tab["BD"],j,b)-be)/take
    pred=.5*(data1+data2)
    return dict(gain=all_gain, common_pp=cc, onshared=100*change/csum,
                avg_prediction=pred, avg_selection=all_gain-pred,
                use_D_filter=data1,use_B_filter=data2,share=100*csum/take)

def fast_check(c):
    h=counts(c)
    q=knots(c,h)
    a=collapsed(c,h[None,:3])
    s=metrics(a,np.array([[float(v) for v in q]]),True)
    for j,v in enumerate(q):
        slow=coverage(c,h,v)
        assert all(abs(t[0,j]-float(slow[k]))<1e-9 for k,t in s.items())
    return len(q)

def percentiles(vals, points=(.0125,.5,.9875)):
    return [scalar(v) for v in np.quantile(vals,points)]

def block_check(c, length, seed, boot=NBOOT):
    # Recompute both cutoffs after resampling the same consecutive blocks.
    # Blocks include the last partial one and preserve the published file order.
    H=np.stack([counts(c,slice(j,j+length))[:3] for j in range(0,c['n'],length)])
    whole=H.sum(0)
    assert np.array_equal(whole,counts(c)[:3])
    reference=collapsed(c,whole[None,:])
    obs=np.array([float(x) for x in knots(c,whole)])[None,:]
    grid=np.array([.3,.5,.6,.9,1.])
    starts=[]
    sup=[]
    lowG=[]
    lowCC=[]
    obscheck=metrics(reference,obs)
    prev={}
    rng=np.random.default_rng(seed)
    for t in range(0,boot,96):
        samples=min(96,boot-t)
        weights=rng.multinomial(len(H),np.ones(len(H))/len(H),size=samples)
        h=(weights.astype(float)@H.reshape(len(H),-1).astype(float)).reshape(samples,*whole.shape).astype('int64')
        if t==0:
            assert np.array_equal(h[0],np.repeat(H,weights[0],axis=0).sum(axis=0))
        cur=collapsed(c,h)
        starts.extend(cur['onset'])
        g=metrics(cur,np.broadcast_to(grid,(samples,len(grid))),True)
        for k,v in g.items():
            prev.setdefault(k,[]).append(v)
        # Each centered contrast is affine in 1/q between consecutive knots
        # from both curves. Its maximum absolute value occurs at an endpoint.
        yy=cur['knots']
        lu=metrics(cur,yy)
        op=metrics(reference,yy)
        ly=metrics(cur,np.broadcast_to(obs,(samples,obs.shape[1])))
        s1=np.maximum.reduce([np.max(np.abs(r-w),axis=1) for r,w in zip(lu,op)])
        s2=np.maximum.reduce([np.max(np.abs(r-w),axis=1) for r,w in zip(ly,obscheck)])
        sup.extend(np.maximum(s1,s2))
        lowG.extend(np.minimum(lu[0].min(1),ly[0].min(1)))
        lowCC.extend(np.minimum(np.where(yy>=.90,lu[1],np.inf).min(1),
                               np.where(obs>=.90,ly[1],np.inf).min(1)))
        if t==0:
            # An independent exact calculation on a full bootstrap curve.
            trial=h[0]
            vs=knots(c,trial)
            original=knots(c,whole)
            err=0.
            for y0 in set(vs+original):
                one=coverage(c,trial,y0)
                two=coverage(c,whole,y0)
                for key in ['gain','common_pp']:
                    err=max(err,float(abs(one[key]-two[key])))
            assert abs(err-sup[0])<1e-8
            assert abs(float(100*F(at(c,trial)[0]['emp']['fraction']))-starts[0])<1e-9
    # 97.5th percentile of the joint sup norm in each basis (Bonferroni).
    radius=np.quantile(sup,.975)
    return dict(blocks=len(H),length=length,seed=seed,reps=boot,
        qstar_pct=percentiles(starts), sup_radius_pp=scalar(radius),
        lower_gain_30_100=scalar(obscheck[0].min()-radius),
        lower_gain_90_100=scalar(obscheck[0][obs>=.9].min()-radius),
        lower_common_pp_90_100=scalar(obscheck[1][obs>=.9].min()-radius),
        min_rep_gain_30_100=percentiles(lowG),min_rep_common_pp_90_100=percentiles(lowCC),
        positive_all_30_100=scalar(np.mean(np.asarray(lowG)>0)),
        pointwise={k:{str(int(100*q)):percentiles(x) for q,x in zip(grid,np.vstack(v).T)} for k,v in prev.items()})

def robustness(c):
    h=counts(c)
    j=first_pair(c,h)
    def assess(g):
        stats,dx,dy=at(c,g)
        k=first_pair(c,g)
        i,r=int(c['x'][k]),int(c['y'][k])
        q=stats['emp']['q_pct']
        a=coverage(c,g,Q90)
        return dict(N=int(g[0].sum()),qstar_pct=q,first_pair=stats['emp']['first'][0],
                    D_before_through=dx[i:i+2], B_before_through=dy[r:r+2],
                    nested_at_start=bool(dx[i+1]<=dy[r] or dy[r+1]<=dx[i]),
                    at90=decimal(a), at50=decimal(coverage(c,g,F(1,2))))
    main=assess(h)
    assert main['nested_at_start']
    assert main['first_pair']['rank0']==at(c,h)[0]['nominal']['first'][0]['rank0']
    groups=[assess(counts(c,sl)) for sl in (slice(0,c['split']),slice(c['split'],None))]
    without=h.copy()
    without[:,j]=0
    t=coverage(c,h,Q90)
    first=F(int(h[1,j]-h[2,j]))*100/(Q90*c['n'])
    assert max(main['D_before_through'][1],main['B_before_through'][1])<=Q90*c['n']
    dropped=[]
    for start in range(0,c['n'],5000):
        sub=h-counts(c,slice(start,start+5000))
        v=coverage(c,sub,Q90)
        dropped.append([v['gain'],v['onshared'],at(c,sub)[0]['emp']['q_pct']])
    return dict(full=main,preparations=groups,without_first_at90=decimal(coverage(c,without,Q90)),
                first_contribution_pp=scalar(first), first_over_gain_pct=scalar(100*first/t['gain']),
                common_pp_without_reweighting=scalar(t['common_pp']-first),
                leave_one_5000_out={k:[scalar(min(xs)),scalar(max(xs))]
                    for k,xs in zip(['gain90','onshared90','qstar_pct'],zip(*dropped))})

def run():
    data = {p.name: digest(p.read_bytes()) for p in
            (DATA, PREPARATIONS, HERE/"kunlun_model.json", HERE/"record_risk.json", HERE/"X.bin", HERE/"Z.bin")}
    result=dict(data_sha256=data,spec="B7 versus D7, removal of leakage, positive gain favors B7. Errors, onsets and shares in percent. Differences in percentage points. Rank zero is best.",
                bootstrap="Percentiles 1.25%, 50%, 98.75% at individual yields. Radius is 97.5% percentile of sup norm over both contrasts and all yields 30-100% in each basis.")
    for i,b in enumerate("XZ"):
        print("Basis",b,flush=True)
        c=design(b)
        ok=fast_check(c)
        obj=empirical(c)
        obj["word_errors"] = dict(D=int(c["ed"].sum()), B=int(c["eb"].sum()))
        assert ok==obj['knots']
        obj['model']=model_joint(c)
        obj['sensitivity']=robustness(c)
        obj['bootstrap']={}
        for j,length in enumerate([1000,5000]):
            print("Blocks of",length,flush=True)
            obj['bootstrap'][str(length)]=block_check(c,length,SEED+2*i+j)
        result[b]=obj
    return result

def values(obj):
    vals = {}
    for basis in ("X", "Z"):
        case = obj[basis]
        full = case["at_yield"]["100.0"]
        first = case["onset"]["emp"]
        local = case["sensitivity"]["full"]["first_pair"]
        assert local == first["first"][0] and len(first["first"]) == 1
        assert full["share"] == 100 and full["gain"] == full["onshared"]
        assert round(100 * (case["word_errors"]["D"]-case["word_errors"]["B"]) /
                     case["N"], 10) == full["gain"]
        vals.update({
            "kunFull"+basis: f"{full['gain']:.2f}",
            "kunDelta"+basis: f"{full['gain']:.3f}",
            "kunEmp"+basis: f"{first['q_pct']:.2f}",
            "kunModel"+basis: f"{case['onset']['nominal']['q_pct']:.2f}",
            "kunShared"+basis: f"{case['at_yield']['90.0']['onshared']:.3f}",
        })
        lo, _, hi = case["bootstrap"]["1000"]["pointwise"]["gain"]["100"]
        vals["kunFullCI"+basis] = f"[{lo:.3f},{hi:.3f}]"
    x = obj["X"]
    vals["kunFewerX"] = format(x["word_errors"]["D"]-x["word_errors"]["B"], ",").replace(",", "{,}")
    vals["kunUnionX"] = f"{x['union']['emp']['q_pct']:.2f}"
    vals["kunFixedX"] = f"{x['at_yield']['50.0']['use_D_filter']:.3f}"
    return vals

def typeset():
    if not __debug__:
        raise RuntimeError("Run without -O")
    obj = run()
    encoded = json.dumps(obj, indent=2, sort_keys=True, default=lambda v: v.item()) + "\n"
    assert encoded == REFERENCE.read_text("utf8"), REFERENCE.name
    print("Verified first disagreements, word errors and paired block comparisons.", flush=True)
    return values(obj), {}

if __name__ == "__main__":
    print(typeset()[0])
