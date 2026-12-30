"""Compare independent implementations of the graphs, posteriors and matching."""
from bounds import *
import physical as ref
import reverse_test as alt
import itertools
from collections import Counter

def verify_posterior(job,folder,fn):
    name=job['lower']
    p=F(job['p'],100000)
    ed=rates(name,p)
    n=job['N']
    h,g=layouts[name]
    r=128
    cursor=0
    used=set()
    out=[]
    with np.load(folder/f"lower{job['p']}.npz") as data: comp=data['components']
    for j,(b,t,w,q) in enumerate(blocks(name,p,job['parts'])):
        # Recover the first r simulated observations of *each* independent strip.
        rng=np.random.Generator(np.random.Philox(job['seed']))
        assert cursor%4==0
        rng.bit_generator.advance(cursor//4)
        cursor+=n*q.size
        noisy=rng.integers(S,size=(r,*q.shape),dtype=np.uint64)<q
        # Use the local ordered time-major vertices directly, independently of topology().
        index={24*(t+i)+g*y+b:i*h+y for i in range(w) for y in range(h)}
        index[-1]=-1;index[-2]=-2
        syn=np.zeros((r,h*w),dtype=np.uint8)
        graph={}
        for (u,v),prob in ed.items():
            if u not in index or v not in index:continue
            assert (u,v) not in used
            used.add((u,v))
            i,k=index[u],index[v]
            assert i<k
            graph[i,k]=prob
            tt,y=divmod(k,h)
            if i<0:
                t0=tt
                row=0 if i==-2 else 1
            else:
                t0,x=divmod(i,h)
                if x==y:row=2+4*y
                else:
                    if x>y:x,y,t0,tt=y,x,tt,t0
                    row=3+4*x+{0:0,-1:1,1:2}[tt-t0]
            assert q[row,t0]==prob
            syn[:,k]^=noisy[:,row,t0]
            if i>=0:syn[:,i]^=noisy[:,row,t0]
        assert len(graph)==np.count_nonzero(q)
        post,mass=alt.predict(syn,w,graph,fn,h)
        err=float(np.max(abs(comp[:r,j]-np.minimum(post,1-post))))
        assert err<1e-11
        out.append((err,float(np.log2(mass).min())))
    omitted=Counter('group' if u%g!=v%g else 'time' for u,v in set(ed)-used)
    assert all(u>=0 for u,v in set(ed)-used)
    assert omitted==({'time':70} if name=='P' else {'group':1086,'time':132})
    return dict(revealed=dict(omitted),evaluated=r*len(out),max_diff=max(e for e,m in out),min_log2_mass=min(m for e,m in out),kept=len(used))

def verify_upper(job,folder,reference):
    name=job['upper']
    p=F(job['p'],100000)
    ed=rates(name,p)
    n=job['trials']
    with np.load(folder/f"upper{job['p']}.npz") as data: flags=np.unpackbits(data['errors'])
    # Construct the graph independently, preserve the input order for exact matching ties.
    M=pm.Matching()
    for (u,v),abc in reference[name].items():
        z=rate(p,abc)
        args={'weight':math.log((S-z)/z)}
        if u<0:M.add_boundary_edge(v,fault_ids={0} if u==-2 else set(),**args)
        else:M.add_edge(u,v,**args)
    n_test=0
    for start in (0,n//2,n-500):
        assert start*len(ed)%4==0
        rng=np.random.Generator(np.random.Philox(job['matchseed']))
        rng.bit_generator.advance(start*len(ed)//4)
        sizes=np.array(list(ed.values()),np.uint64)
        on=rng.integers(S,size=(500,len(ed)),dtype=np.uint64)<sizes
        u,v=np.array(list(ed)).T
        a,e=np.nonzero(on)
        # Accumulate even and odd row degrees with flat bin counts.
        ids=np.concatenate((a*602+v[e],a*602+u[e]%602))
        rec=np.bincount(ids,minlength=500*602).reshape(500,602)%2
        assert not np.any(rec.sum(axis=1)%2)
        pred=M.decode_batch(np.ascontiguousarray(rec[:,:600].astype('uint8')))[:,0]
        assert np.array_equal(pred!=rec[:,600],flags[start:start+500])
        n_test+=len(pred)
    return n_test

def validate(folder):
    jobs=json.loads(Path(__file__).with_name('plan.json').read_bytes())['cases']
    fn=alt.load()
    tot,err=cs.exact_tests()
    small=alt.small(fn)
    print('Exact checks',tot,err,small,flush=True)
    raw=ref.endpoints(ref.direct())
    reference={}
    for name,(h,g) in layouts.items():
        reference[name]=ref.compress(raw,[g]*h)
        assert weights(name)==reference[name]
    out=dict(forward_tests=tot,forward_error=err,opposite_tests=small,raw=len(raw),cases=[])
    for job in jobs:
        p=F(job['p'],100000)
        vals={name:dem_check(name,p) for name in layouts}
        lo=verify_posterior(job,folder,fn)
        up=verify_upper(job,folder,reference)
        res=dict(noise=str(p),DEM=vals,lower=lo,matching_tests=up)
        print(res,flush=True)
        out['cases'].append(res)
    return out

def regenerate(work):
    """Repeat the four comparisons and check the posterior and graph implementations."""
    import subprocess
    import measure
    from limits import evaluate

    folder = Path(__file__).resolve().parent
    assert work.is_dir() and not any(work.iterdir())
    for name, sub in [('strip','base'), ('reverse','estimates')]:
        source = ROUNDS / sub / (name + '.cpp')
        subprocess.run(['cl','/nologo','/std:c++20','/O2','/arch:AVX2','/fp:precise',
                        '/openmp','/EHsc','/LD',str(source),'/Fe:'+name+'.dll'],
                       cwd=work,check=True)
    # The two solvers use the same source as the 0.2% experiment.
    strips.HERE = alt.HERE = work
    records = work / 'records'
    for which in ('lower','upper'):
        measure.run(which,records)
    assert evaluate(records) == json.loads((folder/'results.json').read_bytes())
    checked = validate(records)
    refcheck = json.loads((folder/'checks.json').read_bytes())
    for key in ('forward_tests','raw'):
        assert checked[key] == refcheck[key]
    assert checked['opposite_tests']['tests'] == refcheck['opposite_tests']['tests']
    for observed, saved in zip(checked['cases'],refcheck['cases'],strict=True):
        assert observed['noise'] == saved['noise']
        assert observed['matching_tests'] == saved['matching_tests']
        for key in ('revealed','evaluated','kept'):
            assert observed['lower'][key] == saved['lower'][key]
    print('All eight sample hashes and both posterior sweeps verified.',flush=True)

if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Run python -B reproduce.py --only crossover --resample from the archive root.')
    regenerate(Path(sys.argv[1]))
