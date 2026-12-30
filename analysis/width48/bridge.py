"""Unbiased Bernoulli experiment for a finite stationary-path lower bound."""
from trial import *
from fractions import Fraction as F
from hashlib import sha256
import statistics_test as st

def halfpath(uv,p,x,seeds,lengths,cap,threads):
    # Return number of logical ones including the observed starting history.
    n=int(uv.max()+1);N,E=x.shape
    assert max(np.bincount(np.where(uv<0,n,uv).ravel()))<1024
    assert (p>0).all() and (p<S//2).all() and min(lengths)>=1
    out=np.zeros(N,np.int32);st=np.zeros((N,4),np.uint64);last=np.zeros_like(x)
    fn=c.CDLL(str(H/'walk.dll')).walk
    arr=lambda d:np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
    I,U,X=map(arr,[np.int32,np.uint64,np.uint8])
    fn.argtypes=[c.c_int]*7+[I,U,X,U,I,I,U,X];fn.restype=None
    fn(n,E,N,0,cap,threads,0,uv,p,x,seeds,lengths,out,st,last)
    z=record(uv,x);zl=record(uv,last)
    assert np.array_equal(z[:,:-2],zl[:,:-2]) and np.array_equal(z[:,-2]^zl[:,-2],st[:,1]&1)
    assert (out>=0).all() and (out<=lengths).all()
    return out,st,last

def experiment(label,N,T,seed,cap=250000,threads=6,save=True):
    t0=time.perf_counter()
    uv,p=graph(label);G=decoder(uv,p)
    # Four independent streams for edge indicators, position, proposal seeds, rounding.
    rng,rj,rs,rc=[np.random.Generator(np.random.Philox(z)) for z in np.random.SeedSequence(seed).spawn(4)]
    wrong=np.zeros(N,dtype=bool);bad=[];badlabel=[];digest=sha256()
    for i in range(0,N,512):
        x=np.asarray(rng.integers(S,size=(min(N-i,512),len(p)),dtype=np.uint64)<p,dtype=np.uint8)
        digest.update(x)
        z=record(uv,x)
        yhat=G.decode_batch(np.ascontiguousarray(z[:,:-2])).ravel()
        err=(z[:,-2]!=yhat)
        wrong[i:i+len(x)]=err
        bad.append(x[err]);badlabel.append(z[err,-2])
    a=np.ascontiguousarray(np.concatenate(bad));y=np.concatenate(badlabel)
    m=len(a)
    pos=rj.integers(T,size=m,dtype=np.int32)
    seeds=rs.bit_generator.random_raw((2,m))
    assert len(np.unique(seeds))==seeds.size
    print('draws',N,'matching failures',m,'sec',round(time.perf_counter()-t0,2),flush=True)
    left,ls,_=halfpath(uv,p,a,seeds[0],pos+1,cap,threads)
    right,rr,_=halfpath(uv,p,a,seeds[1],T-pos,cap,threads)
    ones=left+right-y
    k=np.where(y==1,ones,T-ones) # number of disagreements with the matching decision
    assert np.all((1<=k)&(k<=T)) and np.all(ls[:,3]+rr[:,3]<=T-1)
    toss=rc.integers(0,k,dtype=np.int64)
    wins=(toss<T-k)
    h=np.minimum(1,(T-k)/k)
    n1=int(wins.sum())
    raw=np.zeros(N,dtype=np.int32)
    raw[wrong]=k
    ans=dict(label=label,N=N,T=T,seed=seed,cap=cap,matching_failures=m,
      successes=n1,weighted_percent=100*h.sum()/N,bernoulli_percent=100*n1/N,
      n_mixed=int((k<T).sum()),seconds=time.perf_counter()-t0,
      graph=sha256(uv.tobytes()+p.tobytes()).hexdigest(),draws=digest.hexdigest(),
      counts=sha256(raw.tobytes()).hexdigest(),coins=sha256(toss.tobytes()).hexdigest(),
      total_steps=int(ls[:,0].sum()+rr[:,0].sum()),interrupted=int(ls[:,2].sum()+rr[:,2].sum()))
    if save:
        ident=f'bridge_{label}_{N}_{T}_{seed}'
        np.savez_compressed(H/(ident+'.npz'),raw=raw,toss=toss,pos=pos,seeds=seeds,left=left,right=right,y=y,stats=ls+rr)
        (H/(ident+'.json')).write_text(json.dumps(ans,indent=2)+'\n')
    print(ans,flush=True)
    return ans
if __name__=='__main__':experiment(sys.argv[1],*map(int,sys.argv[2:]))

