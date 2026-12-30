"""Finite-sample certificates. Exact integer arithmetic after one conservative quantization."""
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import json,hashlib,math

def fmt(x,d=9):
    return f"{float(x):.{d}f}"

def evaluate(folder):
    root=Path(__file__).resolve().parent
    spec=root/'plan.json'
    assert hashlib.sha256(spec.read_bytes()).hexdigest()=='9a5243d062df640d4372dd6abd264e4d44068458206e644129873fe071734b1d'
    plan=json.loads(spec.read_bytes())
    out=[]
    assert len(plan['cases'])==4
    K=plan['logcharge']
    numeric=F(plan['numeric_allowance'])
    scale=10**9
    for job in plan['cases']:
        i=job['p']; n=job['N']; m=job['trials']
        with np.load(folder/f'lower{i}.npz') as z:
            loss=z['risk']; sub=z['components']
        assert sub.shape[0] in (128,n) and sub.shape[1]==len(job['parts'])*(3 if job['lower']=='Q' else 1)
        assert loss.shape==(n,)
        assert np.all((sub>=0)&(sub<=.5))
        assert np.array_equal(loss[:len(sub)],(1-np.prod(1-2*sub,axis=1))/2)
        assert np.all((loss>=0)&(loss<=.5))
        # This floor scales by a power of two. The largest integer sum fits in int64.
        assert n*2**39<2**63
        a=F(int(np.sum(np.ldexp(loss,40).astype('int64'))),n*2**40)-numeric
        # For Z in [0,1/2] and true mean mu < sample mean a,
        # Pr{mean >= a} <= exp[-n (a-mu)^2 / a].
        assert a>K/F(n)
        low,high=0,math.floor(scale*a)+1
        while high-low>1:
            mid=(low+high)//2
            if n*(a-F(mid,scale))**2>=K*a:low=mid
            else:high=mid
        L=F(low,scale)
        assert 0<L<a and n*(a-L)**2>=K*a
        with np.load(folder/f'upper{i}.npz') as y:
            assert y['N']==m
            flags=np.unpackbits(y['errors'])
            assert len(flags)==m
            k=int(flags.sum())
        b=F(k,m)
        # For a Bernoulli mean mu>b, Pr{mean <= b} <= exp[-m (mu-b)^2 / (2 mu)].
        tv=F(2305 if job['upper']=='P' else 3345,2**52)
        low,high=math.floor(scale*b),scale
        while high-low>1:
            mid=(high+low)//2
            u=F(mid,scale)-tv
            if u>b and m*(u-b)**2>=2*K*u:high=mid
            else:low=mid
        U=F(high,scale)
        assert U-tv>b and m*(U-tv-b)**2>=2*K*(U-tv)
        q0=(F(1,2)-L)/(F(1,2)-U)
        print('p (%)',i/1000,'lower',job['lower'],n,fmt(a,10),fmt(L),'upper',job['upper'],k,m,fmt(b,10),fmt(U),'joint gap (pp)',fmt(100*(L-U)),'q >',fmt(q0,10))
        def digest(arr):return hashlib.sha256(arr.tobytes()).hexdigest()
        out.append(dict(p=job['p'],lower=job['lower'],n=n,sample_lower_floor=str(a),L=fmt(L),upper=job['upper'],errors=k,m=m,upper_tv=str(tv),U=fmt(U),min_gap_pp=fmt(100*(L-U)),q_exclusive=str(q0),sha_loss=digest(loss),sha_fail=digest(flags.astype(bool))))
    # e^7 > sum through order 18. Joint coverage is at least 1-8 exp(-7).
    fc=1-F(8,1)/sum(F(K**i,math.factorial(i)) for i in range(19))
    assert fc>F('0.9927')
    return dict(cases=out,confidence_lower='0.9927',plan_sha256=hashlib.sha256(spec.read_bytes()).hexdigest())

def typeset():
    """Rebuild the four rows of the crossover table, with directed percentage bounds."""
    root = Path(__file__).resolve().parent
    data = evaluate(root/'records')
    assert data == json.loads((root/'results.json').read_bytes())
    cases = sorted(data['cases'],key=lambda x:x['p'])
    assert [(r['p'],r['upper'],r['lower']) for r in cases] == [
        (80,'P','Q'),(85,'P','Q'),(165,'Q','P'),(170,'Q','P')]
    q = F(4999,5000)
    def fixed(v,d):
        f = v * 10**d
        assert f.denominator == 1
        a,b = divmod(f.numerator,10**d)
        return f'{a}.{b:0{d}d}'
    table = []
    for row in cases:
        L, U = F(row['L']), F(row['U'])
        assert (L-(1-q)/2)/q > U
        assert q>F(row['q_exclusive'])
        lo,hi = row['lower'],row['upper']
        noise = fixed(F(row['p'],1000),3)
        with np.load(root/'records'/f"lower{row['p']}.npz") as sample_file:
            mean = math.fsum(sample_file['risk'])/row['n']
        mean_pct = f'{100*mean:.7f}'
        sample = f"{row['n']:,}"
        counts = f"{row['errors']:,}/{row['m']:,}"
        bounds = {lo:r'\(\ge '+fixed(100*L,7)+r'\)', hi:r'\(\le '+fixed(100*U,7)+r'\)'}
        table.append(' & '.join([noise,lo,sample,mean_pct,hi,counts,bounds['P'],bounds['Q']])+r'\\')
    values = dict(cxLow=fixed(F(cases[1]['p'],1000),3),
                  cxHigh=fixed(F(cases[2]['p'],1000),3),
                  cxKeep=fixed(100*q,2),cxConf=fixed(100*F(data['confidence_lower']),2))
    return values, {'si_crossover.tex':'\n'.join(table)+'\n'}
