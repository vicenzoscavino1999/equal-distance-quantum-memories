"""Independent checks on the temporal oracle. No simulation is needed."""
import itertools, math
import numpy as np
from collections import defaultdict
from fractions import Fraction as F
from strips import S, piece, solver, edges
import geometry_controls as gc
import surface_mc as mc

def topology(h,w):
    # Construct detector signatures directly in layer-major order.
    L=1<<(h*w)
    def v(i,t):return 1<<(i*w+t)
    for t in range(w):
        yield (0,t),v(0,t)^L
        yield (1,t),v(h-1,t)
    for i in range(h):
        for t in range(w):
            if t+1<w:yield (2+4*i,t),v(i,t)^v(i,t+1)
            if i+1<h:
                for j,r in [(t,3),(t-1,4),(t+1,5)]:
                    if 0<=j<w:yield (r+4*i,t),v(i,t)^v(i+1,j)

def exact_tests():
    fn=solver()
    checks=0
    worst=0.
    rng=np.random.default_rng(712821)
    for h,w in [(1,1),(2,2),(2,3),(3,2),(4,1),(4,3),(3,4),(2,6),(6,2),(1,13),(5,3)]:
        M=1<<(w*h)
        pot=list(topology(h,w))
        # Enumerate all joint syndrome/target probabilities in integers.
        P=[1]+[0]*(2*M-1)
        prob=np.zeros((2+4*h,w))
        for ij,mask in pot:
            a=int(rng.integers(1,16))
            prob[ij]=a/32
            P=[(32-a)*z+a*P[i^mask] for i,z in enumerate(P)]
        assert min(P)>0 and sum(P)==32**len(pot)
        n=min(M,2048)
        gauges=np.broadcast_to(prob,(n,*prob.shape)).copy()
        true=np.empty(n)
        for i in range(n):
            target=0
            for ij,mask in pot:
                if rng.integers(2):
                    gauges[i][ij]=1-prob[ij]
                    target^=mask
            u,v=P[target],P[target^M]
            true[i]=float(F(min(u,v),u+v))
        pred=np.empty(n)
        fn(w,h,n,2,gauges,pred)
        worst=max(worst,float(abs(pred-true).max()))
        checks+=n
    assert worst<1e-12
    return checks,worst

def dem_check(p):
    c,grid,raw=mc.memory()
    _,_,matching=mc.projected(c,grid,raw,24,1,1)
    ref={}
    for i,j,x in matching.edges():
        key=(1<<int(i))^((1<<int(j)) if j is not None else 0)
        if x["fault_ids"]:key|=1<<600
        assert key not in ref
        ref[key]=1/(1+math.exp(x["weight"]))
    trial={}
    for ij,m in topology(24,25):
        # Transform layer-major ordering to time-major ordering of the article.
        mask=sum(1<<(i%25*24+i//25) for i in range(600) if m>>i&1)
        if m>>600: mask|=1<<600
        assert p[ij]>0 and mask not in trial
        trial[mask]=int(p[ij])/S
    assert trial.keys()==ref.keys()
    worst=max(abs(trial[k]-ref[k])for k in ref)
    assert worst<1e-12
    cut=int(np.count_nonzero(p)-sum(np.count_nonzero(piece(p,a,b))for a,b in ((0,12),(12,25))))
    assert cut==70
    return len(ref),worst,cut

if __name__=="__main__":
    print(exact_tests())
    print(dem_check(edges(gc)))
