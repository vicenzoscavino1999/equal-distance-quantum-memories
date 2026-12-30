"""Independent check of both projected graph models and frequency denominators."""
from trial import *
from hashlib import sha256
from fractions import Fraction as F
import geometry_controls as gc

def verify_sources(plan):
    # Preserve the pre-sampling plan. The release shares physical.py with
    # the 24-bit analysis and checks both file identities for this change.
    released = {
        'trial.py': (
            '30a9ac2e416df99f0721192ba024ba8e2903586749680c40dcf72e25a4e33b19',
            '941465e04a483eac7f7a9f77bb589b9e415cfc80fc595981c529daacdc16a9d6'),
        'confirm.py': (
            '3399ace8278ede7c942c06bea1da400ca00c860a1808d977c5fbff51ac7e0302',
            'cfd427a762060957f262ecb89cb0d0b2b51c7f33c7560c5a3159198fdc650b1f'),
    }
    assert set(plan['code'])=={'trial.py','confirm.py','exact.py','bridge.py','walk.cpp'}
    for name, recorded in plan['code'].items():
        current=sha256((H/name).read_bytes()).hexdigest()
        if name in released:
            assert (recorded,current)==released[name], name
        else:
            assert current==recorded, name


def verify_graphs():
    ans={}
    for g,h,k,d in [('A',24,2,25),('B',12,4,13)]:
        u,p=graph(g)
        code=gc.model(25,h,k)
        assert gc.distance(code,1200)==d
        ed={}
        # Signature masks from Stim detecting regions are indexed in the compressed basis.
        for (kind,bits),cnt in code.items():
            vs=[i for i in range(1200) if bits>>i&1]
            assert len(vs) in [1,2] and bits>>1200 in [0,1]
            if len(vs)==1:vs=[-1-(bits>>1200)]+vs
            else:assert bits>>1200==0
            v=ed.setdefault(tuple(vs),[0,0,0])
            v[{1:0,4:1,16:2}[kind]]+=cnt
        assert len(u)==len(ed)==len(p)
        cache=set()
        for (a,b),nu in zip(u,p):
            key=(int(a),int(b))
            r,s,t=ed.pop(key)
            a=int(nu)
            if (r,s,t,a) in cache:continue
            cache.add((r,s,t,a))
            bias=F(249,250)**(8*r)*F(374,375)**(4*s)*F(1871,1875)**t
            assert F(S-2*a,S)**8>=bias>F(S-2*a-2,S)**8
        assert not ed
        ans[g]=dict(effective_distance=d,n=len(p),classes=len(cache),
                    max_degree=int(np.bincount(np.where(u<0,1200,u).ravel()).max()),
                    sha=sha256(u.tobytes()+p.tobytes()).hexdigest())
    return ans
def check_endpoint(n,k,p,lower,inv):
    # For the lower end check P(X <= k-1)>1-1/inv, for the upper P(X<=k)<1/inv.
    a,b=p.numerator,p.denominator
    assert 0<a<b
    t=k-int(lower)
    c=1;v=1;w=b-a
    for j in range(1,t+1):
        c=c*(n-j+1)//j
        v=v*w+c*a**j
    val=v*w**(n-t)
    if lower:assert val*inv > (inv-1)*b**n
    else:assert val*inv < b**n
def resultcheck(ans):
    d=json.loads((H/'design.json').read_text())
    r=json.loads((H/'result.json').read_text())
    assert r['design_sha']==sha256((H/'design.json').read_bytes()).hexdigest()
    verify_sources(d)
    x=r['A']
    assert x['graph']==ans['A']['sha'] and x['N']==d['nA'] and x['T']==d['length']
    assert x['seed']==d['seedA'] and r['B']['seed']==d['seedB']
    a=np.load(H/f"bridge_A_{x['N']}_{x['T']}_{x['seed']}.npz")
    n=x['N'];T=x['T']
    Y=a['y'].astype(int);L=a['left'];R=a['right'];pos=a['pos']
    assert np.all((L>=0)&(L<=pos+1)) and np.all((R>=0)&(R<=T-pos))
    same=(np.where(Y,L,pos+1-L)+np.where(Y,R,T-pos-R))-1
    assert (same>=1).all() and (same<=T).all()
    assert np.array_equal(a['raw'][a['raw']>0],same)
    assert len(same)==x['matching_failures']
    assert ((a['toss']>=0)&(a['toss']<same)).all()
    k=int(np.sum(a['toss']+same<T))
    assert k==x['successes']
    b=np.load(H/'testB.npy')
    assert b.size==d['nB'] and int(b.sum())==r['B']['k'] and set(np.unique(b))=={0,1}
    assert sha256(b.tobytes()).hexdigest()==r['B']['flags']
    lim=r['decision'];K=d['inverse_tail']
    # Undo coupling corrections and check tail probabilities at the original rational points.
    check_endpoint(n,k,F(lim['L'])+F(ans['A']['n'],S),True,K)
    check_endpoint(b.size,int(b.sum()),F(lim['U'])-F(ans['B']['n'],S),False,K)
    assert F(str(lim['L_A_pct']))/100<=F(lim['L']) and F(str(lim['U_B_pct']))/100>=F(lim['U'])
    assert F(str(lim['gap_pp']))==F(str(lim['L_A_pct']))-F(str(lim['U_B_pct']))
    return dict(A_successes=k,B_errors=int(b.sum()),lower=str(lim['L']),upper=str(lim['U']),integer_tails='verified')
if __name__=='__main__':
    check=verify_graphs()
    if (H/'result.json').exists():check['direct']=resultcheck(check)
    print(check,flush=True)
    (H/'checks.json').write_text(json.dumps(check,indent=2)+'\n')
