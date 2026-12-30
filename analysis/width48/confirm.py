"""One prespecified fixed-size comparison on fresh independent streams."""
from bridge import *
from pathlib import Path
import platform
from scipy.stats import binom
import scipy
def digest(name):
    return sha256((H/name).read_bytes()).hexdigest()
def matching_test(N,seed):
    t=time.perf_counter()
    uv,p=graph('B');G=decoder(uv,p)
    assert G.num_detectors==1200 and G.num_edges==len(uv)
    rng=np.random.Generator(np.random.Philox(seed));d=sha256()
    flags=np.zeros(N,dtype=np.uint8)
    for i in range(0,N,512):
        x=(rng.integers(S,size=(min(512,N-i),len(p)),dtype=np.uint64)<p).astype(np.uint8)
        d.update(x)
        z=record(uv,x)
        flags[i:i+len(x)]=G.decode_batch(np.ascontiguousarray(z[:,:-2])).ravel()^z[:,-2]
    np.save(H/'testB.npy',flags)
    return dict(N=N,k=int(flags.sum()),seed=seed,draws=d.hexdigest(),flags=sha256(flags).hexdigest(),seconds=time.perf_counter()-t)
def limits(plan,k,l):
    inv=plan['inverse_tail']
    ea,eb=[len(graph(z)[1]) for z in ['A','B']]
    L=st.bin_limits(plan['nA'],k,inv,F(ea,S))[0]
    U=st.bin_limits(plan['nB'],l,inv,F(eb,S))[1]
    threshold=F(123374,10**7)
    a=F(math.floor(L*10**7),10**7);b=F(math.ceil(U*10**7),10**7)
    return dict(L=str(L),U=str(U),L_A_pct=float(a*100),U_B_pct=float(b*100),gap_pp=float((a-b)*100),
              confidence=1-2/inv,critical=bool(a>b),archived_test=bool(a>threshold),
              edges=[ea,eb],relative_lower_pct=math.floor(10000*(a-b)/a)/100)
def main():
    plan=json.loads((H/'design.json').read_text())
    from crosscheck import verify_sources
    verify_sources(plan)
    a=experiment('A',plan['nA'],plan['length'],plan['seedA'],plan['maxlen'],plan['threads'])
    b=matching_test(plan['nB'],plan['seedB'])
    lim=limits(plan,a['successes'],b['k'])
    ans=dict(A=a,B=b,decision=lim,python=platform.python_version(),pm=pm.__version__,numpy=np.__version__,
             scipy=scipy.__version__,design_sha=digest('design.json'))
    print(b,lim,flush=True)
    (H/'result.json').write_text(json.dumps(ans,indent=2)+'\n')
if __name__=='__main__':main()
