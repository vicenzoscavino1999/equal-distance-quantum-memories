from pathlib import Path
import json,math,hashlib,sys
import numpy as np
from scipy.stats import beta
import surface_mc as mc
HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE/'design.json').read_text())
META=SPEC['curve']

def make():
    tr=mc.memory()
    c,grid,raw=tr
    n,b=META['shots'],META['batch']
    assert (mc.D,mc.T,mc.P)==(25,25,.002) and n%b==0
    sample=c.compile_detector_sampler(seed=META['seed'])
    dig=hashlib.sha256()
    # Store only the Z sector. Fold after forming the full record.
    raw_shots=np.empty((n,len(grid.ravel())),np.uint8)
    truth=np.empty(n,np.uint8)
    for j in range(0,n,b):
        x,y=sample.sample(b,separate_observables=True)
        dig.update(np.packbits(x,axis=1).tobytes())
        dig.update(np.packbits(y[:,0]).tobytes())
        raw_shots[j:j+b]=x[:,grid.ravel()]
        truth[j:j+b]=y[:,0]
    pos=np.full(c.num_detectors,-1,dtype=int)
    pos[grid.ravel()]=np.arange(grid.size)
    layouts=META['path']+META['controls']
    mistakes=np.zeros((n,len(layouts)),bool)
    for k,(h,g) in enumerate(layouts):
        order,idx,dec=mc.projected(*tr,h,g,1)
        which=pos[order]
        assert min(which)>=0 and dec.num_detectors==25*h*g
        for j in range(0,n,b):
            a=raw_shots[j:j+b]
            syn=np.bitwise_xor.reduceat(a[:,which],idx,axis=1,dtype=np.uint8)
            if j==0:
                tensor=a.reshape(b,26,24,13)[:,:,:h,:].copy()
                tensor[:,-2]^=tensor[:,-1]
                groups=np.arange(13)*g//13
                alt=np.stack([tensor[:,:-1,:,groups==i].sum(3)%2 for i in range(g)],axis=-1)
                assert np.array_equal(alt.reshape(b,-1),syn)
            mistakes[j:j+b,k]=dec.decode_batch(np.ascontiguousarray(syn))[:,0]!=truth[j:j+b]
        print(h,g,h*g,int(mistakes[:,k].sum()),flush=True)
    return mistakes,dig.hexdigest(),hashlib.sha256(str(c).encode()).hexdigest()

def summarize(flags,dig,circ):
    layouts=META['path']+META['controls']
    n=META['shots']
    assert flags.shape==(n,len(layouts)) and flags.dtype==np.bool_
    a=META["family_alpha"]/(2*len(layouts))
    def ce(k,side):
        if side=='lo':return float(beta.ppf(a,k,n+1-k)) if k else 0.
        return float(beta.isf(a,k+1,n-k)) if k<n else 1.
    rows=[]
    for j,(h,g) in enumerate(layouts):
        k=int(flags[:,j].sum())
        rows.append(dict(h=h,g=g,b=h*g,rank=25*h*g,d_eff=h+1,fail=k,error=k/n,
                         lo=ce(k,'lo'),hi=ce(k,'hi'),series='path' if j<len(META['path']) else 'control'))
    k=rows[0]['fail']
    assert layouts[0]==SPEC['upper']['layout']
    upper=float(beta.isf(SPEC['upper']['alpha'],k+1,n-k))
    gates={}
    for v in META["targets"]:
        hit=next((z['b'] for z in rows[:len(META["path"])] if z['hi']<v),None)
        gates[str(v)]=dict(first=hit,unresolved=[z['b'] for z in rows[:len(META["path"])] if (hit is None or z['b']<hit) and z['lo']<=v<=z['hi']])
    return dict(n=n,hashes=dict(shots=dig,stim=circ,flags=hashlib.sha256(flags.tobytes()).hexdigest()),upper8x3=upper,rows=rows,gates=gates)

if __name__=='__main__':
    flags,raw,circ=make()
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    np.savez_compressed(out/'curve.npz',flags=flags)
    (out/'curve.json').write_text(json.dumps(summarize(flags,raw,circ),indent=2)+'\n',encoding='utf-8')
