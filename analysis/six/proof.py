"""Finite strip, percolation and yield bounds of S3. Pass --rebuild-paths for the C++17 replay."""
from pathlib import Path
import os,sys,shutil,subprocess,tempfile,time,json,hashlib
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import independent,dem,bounds,weights_crosscheck,geometry
import numpy as np
from fractions import Fraction as F
from transfer import gen
from scipy.sparse import csr_matrix

root=Path(__file__).resolve().parent
def compile_cpp(name,tmp):
    namepath=root/(name+'.cpp')
    program=tmp/(name+('.exe' if os.name=='nt' else ''))
    if shutil.which('cl'):
        cmd=['cl','/nologo','/EHsc','/std:c++17','/O2','/openmp',str(namepath),'/Fe:'+str(program)]
    else:
        cmd=[os.environ.get('CXX','c++'),'-std=c++17','-O3',str(namepath),'-o',str(program)]
        if os.environ.get('OPENMP')=='1':cmd.append('-fopenmp')
    subprocess.run(cmd,check=True,cwd=tmp)
    return program
def finite_python(saved,expected):
    """Reconstruct the five-step paths and both finite bounds for 24 groups."""
    assert bounds.run()==expected["crossings"]
    assert independent.posterior()==expected["posterior"]
    assert geometry.verify()==saved["local"]
    graph,wall,_=gen(5)
    n=len(graph)
    with tempfile.TemporaryDirectory() as folder:
        filename=Path(folder)/"graph.bin"
        with filename.open("wb") as f:
            np.array([n,0,0,0],np.int64).tofile(f)
            graph.astype(np.int32).tofile(f)
            wall.astype(np.uint8).tofile(f)
        assert independent.recalc(filename)==expected["low_noise"]
    i,l=np.nonzero(graph>=0)
    dt=np.array([0,0,1,-1,-1,1,1,-1])[l%8]
    dx=np.array([1,-1,0,0,1,-1,1,-1])[l%8]
    M=10**8
    for src in saved["strip24"]:
        j=src["h"]//2
        alpha=F(src["alpha"])
        data,first,last=weights_crosscheck.row(j,24,F(".078"),alpha,F(".853"))
        weights=np.array(data.split()[3:],dtype=np.int64).reshape(2,3,17)
        assert weights.min()>0 and weights.max()<=M
        operators=[]
        for final in range(2):
            for r in range(3):
                ok=np.ones(len(i),bool) if not r else (((wall[i]&r)>0)&(dt<=0 if r==1 else dt>=0))
                if final:ok&=(dx<=0)
                a=weights[final,r]
                P=csr_matrix((a[l[ok]],(i[ok],graph[i[ok],l[ok]])),shape=(n,n))
                reset=a[16] if not r else np.where((wall&r)>0,a[16],0)
                operators.append((P,reset,final))
        def update(v):
            assert 0<=v.min() and int(v.max())<(2**63-1-M-M*M)//(17*M)
            return np.maximum.reduce([P@v+reset*v[0]+flag*M*M for P,reset,flag in operators])
        v=np.zeros(n,dtype=np.int64)
        for step in range(113):
            v=(update(v)+M-1)//M
            if step==109:v=(101*v+99)//100
        assert n==src['states'] and v[0]==src['v_start']
        assert min(v)>0 and min(M*v-update(v))==src['min_slack']>0
        assert hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()==src['v_hash']
        h=2*j
        assert alpha>F(h+2,h+1)
        upper=F(int(v[0]),M)*24*((24*(h+1)-1)*first+last)*last*alpha**(1-h)
        assert upper==F(src['bound']) < (F('.0362') if j==10 else F('.0000078'))
        D=F(saved["front"][int(j==15)]["missed"])
        assert D==(F(".7423741") if j==10 else F(".569696"))
        assert 1-D/(1-2*upper)**2>(F(".137") if j==10 else F(".43"))
    print("Finite comparison verified.",flush=True)

def full(saved):
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        res={}
        circuit=compile_cpp('circuit',tmp)
        print("Gate-level propagation and Stim comparison",flush=True)
        stim_test=dem.verify(circuit)
        print(stim_test,flush=True)
        stim_test.pop('max_abs_error')
        res['circuits']=stim_test
        orig=compile_cpp('automaton',tmp)
        other=compile_cpp('replay',tmp)
        graph=tmp/'transitions.bin'
        for size in (5,):
            print("Checking all path histories for horizon",size,flush=True)
            subprocess.run([str(orig),str(size),str(graph)],check=True)
            states,_,raw,arcs=map(int,np.fromfile(graph,dtype=np.int64,count=4))
            target=(6842,64072,21328,221420)
            edges=np.memmap(graph,dtype=np.int32,offset=32,mode='r',shape=(states,16))
            total=sum(np.count_nonzero(edges[i:i+100000]>=0) for i in range(0,states,100000))
            del edges
            assert (states,total,raw,arcs)==target
            res['low_noise']=independent.recalc(graph)
            res['horizon_'+str(size)]=weights_crosscheck.evaluate(other,graph,size,saved)
    return res

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions. Remove -O.")
    saved=json.loads((root/"certificate.json").read_text())
    expected=json.loads((root/"finite_bounds.json").read_text())
    finite_python(saved,expected)
    if "--rebuild-paths" in sys.argv:
        rebuilt=full(saved)
        for key in ("circuits","low_noise","horizon_5"):
            assert rebuilt[key]==expected[key],key
        print("Circuit and path reconstructions agree.")
