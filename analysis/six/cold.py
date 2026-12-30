"""Finite low-noise direction, for every positive common retention."""
from transfer import *
import hashlib
from collections import defaultdict
M=10**7
def verify():
    t,wall,stats=gen(5)
    n=len(t)
    rows,labels=np.nonzero(t>=0)
    dst=t[rows,labels]
    dt=np.array(pc.STEPS)[labels%8,1]
    # Whole layers. For d>=37, K <= k(d+1), p=.001/(d+1).
    y=F(1001,10**6)
    assert F(1,1000)/(1-F(2,38000))<y
    mat=[]
    for r,k in enumerate([60,134,70]):
        prob=[(1-pc.taylor(F(a,15)*y,11))/2 for a in (k,54,16,8)]
        w=[]
        for l in range(16):
            dx,ds=pc.STEPS[l%8]
            j=(l%8)//2
            z=F(41,50)**pc.COST[j]
            w.append(pc.ceil(M*F(5)**dx*((1-prob[j])*z if l<8 else prob[j]/z)))
        assert 0<min(w) and max(w)<M
        I=(((wall[rows]&r)>0)&((dt<=0) if r==1 else (dt>=0))) if r else slice(None)
        mat.append(sp.csr_matrix((np.array(w,dtype=np.int64)[labels[I]],(rows[I],dst[I])),shape=(n,n)))
    def apply(v):
        assert v.dtype==np.int64 and int(v.min())>0 and (16*M*int(v.max())+M*M+M)<2**63
        return np.maximum.reduce([T@v for T in mat])
    v=np.full(n,M,dtype=np.int64)
    for _ in range(150):
        v=M+(apply(v)+M-1)//M
    v=(v*101+99)//100
    assert np.all(M*M+apply(v)<=M*v)
    assert int(v[0])<16*M
    # All accesses have K_at_most=134(d+1); gamma=beta^cost=1/15.
    assert F(1,15)+15*134*y/30 < F(134,1000)
    assert 16*F(134,1000)**2<F(3,10)
    # First group's last-time chain. Interior columns 2,...,2j+1 contribute
    # >=236 per pair, column 1 contributes >=82 on every traversed cut.
    u=F(236,360000)
    assert 82*12>=236*2 and u/(1+u)>F(1,1527)
    def ratio(d):return F(3*d,10*5**(d-2))*2*1527**((d-1)//6+1)
    assert ratio(37)<1 and F(49,37)*F(1527**2,5**12)<1
    return dict(v0=int(v[0]),M=M,states=n,ratio_37=str(ratio(37)),
            sha256=hashlib.sha256(v.tobytes()).hexdigest())

if __name__=='__main__':print(verify())
