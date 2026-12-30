"""Decode the original shots in shuffled order, with an independent projection."""
from physical import *
import surface_mc as mc
import time
def run():
    t=time.perf_counter(); c=circuit();tr=mc.memory()
    rows=spec['published']['curve']
    samples=rows['shots'];bs=rows['batch']
    ref=np.load(BASE/'data'/'curve.npz')['flags']
    digest=hashlib.sha256()
    sam=c.compile_detector_sampler(seed=rows['seed'])
    coords=c.get_detector_coordinates()
    keep=sorted((int(v[2]),int(v[1]),int(v[0]),j) for j,v in coords.items() if (v[0]+v[1])%4==0)
    idx=[r[-1] for r in keep]
    data=np.empty((samples,25,24,13),np.uint8)
    truth=np.empty(samples,np.uint8)
    for i in range(0,samples,bs):
        x,y=sam.sample(bs,separate_observables=True)
        digest.update(np.packbits(x,axis=1).tobytes())
        digest.update(np.packbits(y[:,0]).tobytes())
        X=x[:,idx].reshape(bs,26,24,13)
        X[:,24]^=X[:,25]
        data[i:i+bs]=X[:,:25]
        truth[i:i+bs]=y[:,0]
    assert digest.hexdigest()==json.loads((BASE/'data'/'curve.json').read_text())['hashes']['shots']
    rng=np.random.default_rng(130456)
    mismatches=[]; tests=0
    # Change shot order, batch length, and projection implementation.
    for j,(h,g) in enumerate(rows['path']+rows['controls']):
        _,_,solver=mc.projected(*tr,h,g,1)
        order=rng.permutation(samples)
        n=0
        for i in range(0,samples,317):
            which=order[i:i+317]
            x=data[which,:,:h,:]
            bits=np.stack([np.bitwise_xor.reduce(x[:,:,:,math.ceil(13*k/g):math.ceil(13*(k+1)/g)],axis=-1) for k in range(g)],axis=-1)
            z=solver.decode_batch(np.ascontiguousarray(bits.reshape(len(which),-1)))
            n+=int(np.count_nonzero((z[:,0]^truth[which])!=ref[which,j]))
            tests+=len(which)
        print('layout',j,'differences',n,round(time.perf_counter()-t,1),flush=True)
        mismatches.append(n)
    save('order_results',dict(all_decisions=tests,shot_hash=digest.hexdigest(),mismatches=mismatches))
if __name__=='__main__':run()
