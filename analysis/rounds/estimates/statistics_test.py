"""Independent checks of all confidence limits using directed binomial recurrences."""
from physical import *
from decimal import Decimal as D, localcontext, ROUND_FLOOR, ROUND_CEILING
from scipy.stats import beta
def side(n,k,a,b,inv,upper):
    # At probability a/b, upper wants P(X<=k)<=1/inv, lower wants
    # P(X<=k-1)>=1-1/inv. All inputs, including 1-a/b, terminate.
    with localcontext() as ctx:
        ctx.prec=64;ctx.rounding=ROUND_CEILING if upper else ROUND_FLOOR
        assert 0<a<b and b==10**(len(str(b))-1)
        v=(D(b-a)/b)**n
        z=v
        for i in range(1,k+int(upper)):
            v=v*((n+1-i)*a)/(i*(b-a))
            z+=v
        return (z*inv<1 if upper else z*inv>inv-1)
def bin_limits(n,k,inv,tv=F(0),onesided=False):
    # Use beta quantiles only as starting guesses, and round 1 extra grid point outward.
    b=10**11
    lo=0 if k==0 or onesided else math.floor(b*beta.ppf(1/inv,k,n-k+1))-1
    hi=b if k==n else math.ceil(b*beta.isf(1/inv,k+1,n-k))+1
    if lo:assert side(n,k,lo,b,inv,False)
    if hi<b:assert side(n,k,hi,b,inv,True)
    return [max(F(0),F(lo,b)-tv),min(F(1),F(hi,b)+tv)]
def paired(w,i,j):
    a,b=w[:,i],w[:,j]
    l=int(np.count_nonzero(a & ~b));r=int(np.count_nonzero(~a & b))
    s=1;z=1
    for i in range(1,min(l,r)+1):
        z=z*(l+r-i+1)//i;s+=z
    prob=F(min(2*s,1<<(l+r)),1<<(l+r))
    return [l,r,(l-r)/len(w),format(D(prob.numerator)/D(prob.denominator),'.9E')]
def hoeff(v,t,inv):
    n=len(v)
    avg=sum(min(t,F(float(u))) for u in v)/n
    g=float(t)*math.sqrt(math.log(inv)/(2*n))
    L=F(math.floor((float(avg)-g-1e-8)*10**6),10**6)
    diff=avg-F(1,10**8)-L
    assert diff>0
    x=2*n*diff**2/t**2
    # Positive partial sum certifies the outward-rounded decision.
    assert sum(x**j/math.factorial(j) for j in range(45))>inv
    return L,float(avg)
def stats(old):
    if old:
        flags=np.load(BASE/'data'/'curve.npz')['flags']
        risk=np.load(BASE/'data'/'strip.npz')['risk']
        temp=json.loads((BASE/'data'/'curve.json').read_text())
        assert flags.shape==(50000,19) and len(risk)==20000
        assert hashlib.sha256(flags.tobytes()).hexdigest()==temp['hashes']['flags']
        tv=F(0);inv=200;ts=[F(1,2)]
        pairs=[(15,0),(5,6)]
    else:
        flags=np.load(HERE/'match_fresh.npz')['flags']
        risk=np.load(HERE/'reverse_fresh.npz')['loss']
        assert flags.shape==(100000,27) and len(risk)==12000
        tv=F(43513,S);inv=300;ts=[F(1,2),F(17,50)]
        pairs=[(15,0),(5,6),(5,23),(5,24),(23,24),(21,23),(22,24)]
    rows=[]
    n=len(flags)
    for j,k in enumerate(flags.sum(axis=0).tolist()):
        a,b=bin_limits(n,k,40*flags.shape[1],tv)
        if old:
            orig=temp['rows'][j]
            assert k==orig['fail'] and a<=F(orig['lo']) and b>=F(orig['hi'])
            assert orig['lo']-float(a)<5e-11 and float(b)-orig['hi']<5e-11
        rows.append(dict(index=j,bits=sum(spec['designs'][j]),k=k,n=n,lo=float(a),hi=float(b),
                         decision='below' if b<F(1,100) else 'above' if a>F(1,100) else 'unresolved'))
    U=bin_limits(n,rows[0]['k'],inv,tv,True)[1]
    U=F(math.ceil(U*10**6),10**6)
    L={};means={}
    for t in ts:L[t],means[str(t)]=hoeff(risk,t,inv)
    threshold=min((t-L[t])/(t-U) for t in ts)
    differences={}
    for x in (82,85,86,90,95,100):
        q=F(x,100);a=max((z-t*(1-q))/q for t,z in L.items())
        differences[str(x)]=[float(a),float(a-U)]
    if old:
        assert threshold==F(341001,397978) and U==F(102022,10**6)
        assert L[F(1,2)]==F(158999,10**6)
        assert differences['90']==[.12111,.019088]
    return dict(rows=rows,nominal_main=.99,nominal_series=.95,
                tau_bounds={str(t):str(z) for t,z in L.items()},means=means,threshold=str(threshold),threshold_numeric=float(threshold),
                U=str(U),by_yield=differences,paired={f'{a} vs {b}':paired(flags,a,b) for a,b in pairs})
if __name__=='__main__':
    for old in (True,False):
        d=stats(old)
        save('stats_initial' if old else 'stats_independent',d)
        print({k:v for k,v in d.items() if k!='rows'})
