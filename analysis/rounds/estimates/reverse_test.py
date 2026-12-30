"""Independent optimal posterior elimination. The DLL never sees sampled errors."""
from physical import *
import ctypes as ct
import time
from scipy.stats import binom
def load():
    lib=ct.CDLL(str(HERE/('reverse.dll' if os.name=='nt' else 'reverse.so')))
    fn=lib.posterior
    arr=lambda d:np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_int]*4+[arr(np.int32),arr(float),arr(np.uint8),ct.c_int,arr(float)]
    fn.restype=None
    return fn

def schedule(rates,w,h=24):
    # Physical coordinates (layer,time) run backwards from the unmarked edge.
    ev=[];pr=[];used=set()
    def ix(y,t):return h*t+y
    def add(i,j,mask,shut=-1):
        uv=tuple(sorted((i,j)))
        if i==j:
            assert shut==i and i>=0;p=0
        else:
            assert uv not in used
            used.add(uv)
            p=rates[uv]
        ev.append((mask,shut));pr.append(p/S)
    live=[1<<i for i in range(w)];free=1<<w
    for t in range(w):add(-1,ix(h-1,t),live[t])
    for y in reversed(range(h)):
        nxt=[free]+live[:-1]
        for t in range(w):
            i=ix(y,t)
            if t<w-1:add(i,ix(y,t+1),live[t]|live[t+1])
            if y:
                if t:add(i,ix(y-1,t-1),live[t]|nxt[t-1])
                add(i,ix(y-1,t),live[t]|nxt[t])
                add(i,ix(y-1,t+1) if t<w-1 else i,live[t],i)
            else:add(-2,i,live[t],i)
        free=live[-1];live=nxt
    assert used==set(rates)
    assert sorted(shut for _,shut in ev if shut>=0)==list(range(w*h))
    return np.array(ev,dtype='i4'),np.array(pr,dtype='f8')

def predict(syn,w,rates,fn,h=24):
    ev,pr=schedule(rates,w,h)
    ans=np.empty((len(syn),2))
    fn(w+1,len(ev),len(syn),6,ev,pr,np.ascontiguousarray(syn),syn.shape[1],ans)
    assert np.min(ans[:,1])>2.**-600 and np.max(ans[:,1])<=1
    return ans[:,0],ans[:,1]

def piece(P,a,b):
    z={}
    for (i,j),x in P.items():
        if (i<0 or a*24<=i<b*24) and a*24<=j<b*24:
            z[i if i<0 else i-24*a,j-24*a]=rate(x)
    return z
def old_masks(specs,w,N,rng):
    # Map only used to recover the old draws, not to contract the strip.
    lanes=[]
    for i,j in specs:
        b,x=divmod(j,24)
        if i<0:row,t=(0 if i==-2 else 1),b
        else:
            a,y=divmod(i,24)
            if y==x:row,t=2+4*y,a
            else:
                if y>x:x,y,a,b=y,x,b,a
                row,t=2+4*y+{0:1,-1:2,1:3}[b-a],a
        lanes.append(row*w+t)
    assert len(lanes)==len(set(lanes))
    return lanes
def draw(sizes,w,N,rng,old=False):
    probs=np.array(list(sizes.values()),np.uint64)
    lanes=old_masks(sizes,w,N,rng) if old else None
    syndromes=np.zeros((N,24*w),dtype='u1')
    labels=np.zeros(N,dtype='u1')
    u,v=np.array(list(sizes)).T
    for start in range(0,N,250):
        m=min(250,N-start)
        if old:
            draws=rng.integers(S,size=(m,98*w),dtype=np.uint64)[:,lanes]
        else:
            draws=rng.integers(S,size=(m,len(v)),dtype=np.uint64)
        r,e=np.nonzero(draws<probs);r+=start
        np.bitwise_xor.at(syndromes,(r,v[e]),1)
        inner=u[e]>=0
        np.bitwise_xor.at(syndromes,(r[inner],u[e[inner]]),1)
        np.bitwise_xor.at(labels,r[u[e]==-2],1)
    return syndromes,labels
def small(fn):
    # Exact integer distribution for all syndromes on small absolute graphs.
    tests=0;er=em=0
    for h,w in [(1,1),(1,6),(2,1),(2,4),(3,2),(4,3),(3,5),(5,3)]:
        E=[]
        for y in range(h):
            for t in range(w):
                i=t*h+y
                if y==0:E.append((-2,i))
                if y==h-1:E.append((-1,i))
                if t:E.append((i-h,i))
                if y:
                    for x in range(max(0,t-1),min(w,t+2)):
                        E.append(tuple(sorted((i,x*h+y-1))))
        n=1<<(w*h)
        q=[1]+[0]*(2*n-1)
        rates={}
        rng=np.random.default_rng(131*h+w)
        for a,b in E:
            v=(0 if a==-1 else n if a==-2 else (1<<a))^(1<<b)
            u=int(rng.integers(1,32));rates[a,b]=u*(S//32)
            q=[(32-u)*c+u*q[j^v] for j,c in enumerate(q)]
        A=np.array([F(q[i+n],q[i]+q[i+n]) for i in range(n)],float)
        B=np.array([F(q[i]+q[i+n],32**len(E)) for i in range(n)],float)
        X=((np.arange(n)[:,None]>>np.arange(w*h))%2).astype(np.uint8)
        r,m=predict(X,w,rates,fn,h)
        tests+=n;er=max(er,float(np.max(abs(r-A))));em=max(em,float(np.max(abs(m/B-1))))
    assert er<1e-11 and em<1e-11
    return dict(tests=tests,abs_error=er,rel_mass_error=em)
def run():
    fn=load();t=time.perf_counter()
    P=compress(endpoints(direct()),[1]*24)
    result=small(fn)
    print('Small',result,flush=True)
    for old in (False,True):
        if old:
            ref=np.load(BASE/'data'/'strip.npz')
            rng=np.random.default_rng(spec['published']['lower']['seed'])
            N=spec['n_old_checks']
        else:
            rng=np.random.Generator(np.random.Philox(spec['seeds']['syndrome']))
            N=spec['n_new_P']
        probs=[];targets=[];logs=[]
        for j,(a,b) in enumerate([(0,12),(12,25)]):
            vals=piece(P,a,b)
            X,Y=draw(vals,b-a,N,rng,old)
            for i in range(0,N,1000):
                z,m=predict(X[i:i+1000],b-a,vals,fn)
                if not i:
                    pr=np.empty(N);ev=np.empty(N)
                pr[i:i+len(m)]=z;ev[i:i+len(m)]=m
                loss=np.minimum(z,1-z)
                if old:assert np.max(abs(ref['parts'][i:i+len(z),j]-loss))<1e-10
                if i%3000==0:print('Archive' if old else 'Fresh',a,b,i,'elapsed',round(time.perf_counter()-t,2),float(loss.mean()),flush=True)
            probs.append(pr);targets.append(Y);logs.append(np.log2(ev))
        pr=np.stack(probs,axis=-1)
        z=np.minimum(pr,1-pr)
        risk=z[:,0]+z[:,1]-2*z[:,0]*z[:,1]
        target=targets[0]^targets[1];guess=(pr[:,0]>.5)^(pr[:,1]>.5)
        min_log=float(np.min(logs))
        obj=dict(mean=float(np.mean(risk)),freq=float(np.mean(target!=guess)),minimum_log2_mass=min_log)
        if old:
            obj.update(max_error=float(np.max(abs(ref['parts']-z))),max_risk_error=float(np.max(abs(ref['risk']-risk))))
        else:
            np.savez_compressed(HERE/'reverse_fresh.npz',post=pr,labels=np.stack(targets,axis=-1),loss=risk)
        print(obj,flush=True)
        result['archive' if old else 'fresh']=obj
        save('reverse_results',result)
if __name__=='__main__':run()
