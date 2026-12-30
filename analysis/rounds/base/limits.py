"""Independent safeguards for the statistical comparison, including rational one-sided limits."""
from fractions import Fraction as F
from pathlib import Path
from math import factorial
import json,hashlib
import numpy as np
from scipy.stats import beta

def certify(folder):
    from curve import summarize, SPEC
    from distance_floor import verify
    oracle=json.loads((folder/'strip.json').read_text())
    v=json.loads((folder/'curve.json').read_text())
    assert json.loads((folder/'distance.json').read_text())==verify()
    rho=json.loads((folder/'rigidity.json').read_text())
    assert rho['on_paths']==312 and rho['edges']==889 and rho['connected_layers']==24
    with np.load(folder/'curve.npz') as dat:
        assert summarize(dat['flags'],v['hashes']['shots'],v['hashes']['stim'])==v
    with np.load(folder/'strip.npz') as dat:
        a=dat['risk']
        assert np.array_equal(a,(1-np.prod(1-2*dat['parts'],axis=1))/2)
        assert len(a)==oracle['shots']==20000
        assert hashlib.sha256(a.tobytes()).hexdigest()==oracle['digest']
        mu=sum(F.from_float(float(t)) for t in a)/len(a)
        assert F(*oracle['mean_dyadic'])==mu
    # Hoeffding for losses in [0,1/2], with rounding allowance.
    L=F(158999,10**6)
    delta=mu-F(1,10**8)-L
    assert delta>0
    x=8*len(a)*delta**2
    assert sum(x**j/factorial(j) for j in range(32))>200
    # Exact binomial tail under U. Verify p <= U at one-sided alpha=.005.
    n,k=v['n'],v['rows'][0]['fail']
    assert (n,k)==(50000,4927) and v['rows'][0]['h']==8 and v['rows'][0]['g']==3
    U=F(102022,10**6)
    r,b=U.numerator,U.denominator-U.numerator
    term=b**n
    total=term
    for i in range(1,k+1):
        term,rem=divmod(term*(n+1-i)*r,b*i)
        assert not rem
        total+=term
    assert 200*total<(r+b)**n
    qstar=(1-2*L)/(1-2*U)
    assert qstar<F(86,100)
    assert L-U==F(56977,10**6)
    lo90=(L-F(1,20))*F(10,9)
    assert lo90==F(12111,10**5)
    print("Exact comparison checks",float(L),float(U),float(qstar),float(lo90))
    # Compare archived flag totals across adjacent budgets at the 1% threshold.
    return L,U,qstar

if __name__=='__main__':
    certify(Path(__file__).resolve().parent/'data')
