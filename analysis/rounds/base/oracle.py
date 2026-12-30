"""Lower bound for the 24 whole-layer message. Uses a fixed independent sample."""
import os,sys,json,hashlib,math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import geometry_controls
from strips import edges,trial
from check_strip import exact_tests,dem_check
from curve import SPEC

def run(folder):
    pars=SPEC["lower"]
    assert pars['layout']==[24,1] and pars["widths"]==[12,13]
    q=edges(geometry_controls)
    checks,worst=exact_tests()
    graph,delta,cut=dem_check(q)
    print(checks,worst,graph,delta,cut,flush=True)
    n=pars["n"]
    v,d=trial(q,pars["widths"],n,pars["seed"],threads=6)
    assert 0<=min(v)<=max(v)<=.5
    # Recombine the two strip point estimates as dyadic fractions to check
    # all final reductions. A 1e-8 allowance covers binary64 operations.
    exact_avg=sum(F.from_float(float(x)) for x in v)/n
    avg=float(exact_avg)
    assert abs(avg-float(np.mean(v)))<1e-12
    eps=math.sqrt(math.log(1/pars['alpha'])/(8*n))
    lower=math.floor(1.e6*(avg-eps-1.e-8))/1.e6
    out=dict(shots=n,seed=pars['seed'],parts=pars['widths'],exact_tests=checks,
             graph_edges=graph,revealed=cut,mean=avg,by_strip=d.mean(axis=0).tolist(),
             charge=eps,lower=lower,
             mean_dyadic=[exact_avg.numerator,exact_avg.denominator],
             digest=hashlib.sha256(v.tobytes()).hexdigest())
    print(out)
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'strip.npz',risk=v,parts=d)
    (folder/'strip.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':
    run(Path(sys.argv[1]))
