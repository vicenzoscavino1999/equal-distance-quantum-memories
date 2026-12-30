"""Paired fresh validation using the true independent factor representation."""
from physical import *
import pymatching as pm,time
def build(ed,row):
    n=25*sum(row)
    x=compress(ed,row)
    assert stats(x,n)[0]==len(row)+1
    G=pm.Matching()
    for (u,v),abc in sorted(x.items(),key=lambda t:(max(t[0][0],-1),t[0][1])):
        p=rate(abc)/S
        w=math.log((1-p)/p)
        if u<0:G.add_boundary_edge(v,weight=w,fault_ids={0} if u==-2 else set())
        else:G.add_edge(u,v,weight=w)
    assert G.num_edges==len(x) and G.num_fault_ids==1 and G.num_detectors==n
    return G
def run():
    t=time.perf_counter()
    N=spec['n_new_match'];bs=250
    rng=np.random.Generator(np.random.Philox(spec['seeds']['matching']))
    raw=endpoints(direct())
    # One event per independent edge with dyadic truncation. TV error <= 43513/2**52.
    p=np.array([rate(v) for v in raw.values()],dtype=np.uint64)
    u,v=np.array(list(raw.keys())).T
    u=u.copy();u[u==-2]=7800;u[u==-1]=7801
    records=np.empty((N,7800),dtype=np.uint8);truth=np.empty(N,dtype=np.uint8)
    for i in range(0,N,bs):
        on=rng.integers(S,size=(bs,len(raw)),dtype=np.uint64)<p
        a,e=np.nonzero(on)
        z=np.zeros((bs,7802),dtype=np.uint8)
        np.bitwise_xor.at(z,(a,v[e]),1);np.bitwise_xor.at(z,(a,u[e]),1)
        records[i:i+bs]=z[:,:7800];truth[i:i+bs]=z[:,7800]
        if i%20000==0:print('Sampling',i,round(time.perf_counter()-t,1),flush=True)
    digest=hashlib.sha256(records);digest.update(truth)
    print('Sampling finished',digest.hexdigest(),round(time.perf_counter()-t,1),flush=True)
    flags=np.empty((N,len(spec['designs'])),dtype=bool)
    for j,design in enumerate(spec['designs']):
        G=build(raw,design)
        # Direct, consecutive slices with a second parity check by a one-hot matrix.
        idx=np.array(intervals(design)); valid=idx>=0
        assert np.all(np.diff(idx[valid])>=0)
        a=np.where(np.diff(idx[valid],prepend=-1))[0]
        assert len(a)==G.num_detectors
        for i in range(0,N,500):
            arr=records[i:i+500]
            mask=np.bitwise_xor.reduceat(arr[:,valid],a,axis=1)
            if i==0:
                independent=np.zeros((len(arr),G.num_detectors),np.uint8)
                rr,cc=np.nonzero(arr)
                keep=idx[cc]>=0
                np.bitwise_xor.at(independent,(rr[keep],idx[cc[keep]]),1)
                assert np.array_equal(mask,independent)
            flags[i:i+500,j]=G.decode_batch(np.ascontiguousarray(mask)).ravel()!=truth[i:i+500]
        print(j,sum(design),int(flags[:,j].sum()),round(time.perf_counter()-t,2),flush=True)
    np.savez_compressed(HERE/'match_fresh.npz',flags=flags,hash_records=digest.hexdigest())
    print('Shape',flags.shape,'digest',hashlib.sha256(flags.tobytes()).hexdigest())
if __name__=='__main__':run()
