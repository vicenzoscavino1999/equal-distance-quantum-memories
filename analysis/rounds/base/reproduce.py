"""Offline replay. Use --resample for fresh generation at the archived seeds."""
import argparse,os,sys,json,tempfile,subprocess,shutil
from pathlib import Path
if not __debug__:raise RuntimeError("Run without -O.")
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:os.environ[k]="1"
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def build():
    if os.name=='nt':
        subprocess.run(["cl","/nologo","/O2","/openmp","/arch:AVX2","/fp:strict","/std:c++20","/EHsc","/LD","strip.cpp","/Fe:strip.dll"],cwd=HERE,check=True)
    else:
        subprocess.run(["g++","-std=c++20","-O3","-ffp-contract=off","-fopenmp","-fPIC","-shared","strip.cpp","-o","strip.so"],cwd=HERE,check=True)

def replay(tmp,sim):
    import numpy as np
    from curve import make,summarize
    from limits import certify
    from rigidity import verify
    assert verify()==read(DATA/'rigidity.json')
    print("Last-slice rigidity and both ranks checked.",flush=True)
    certify(DATA)
    from crossing import verify as check_crossing
    assert check_crossing()==read(DATA/"crossing.json")
    print("All nine rational inequalities for the low-noise comparison checked.",flush=True)
    print("Exact distance floors, saved rates, and decision limits verified.",flush=True)
    if sim:
        from oracle import run
        build()
        from check_strip import exact_tests,dem_check,edges,gc
        print(exact_tests(),dem_check(edges(gc)),flush=True)
        run(tmp)
        assert read(tmp/'strip.json')==read(DATA/'strip.json')
        with np.load(DATA/'strip.npz') as ref, np.load(tmp/'strip.npz') as new:
            for k in ['parts','risk']: assert np.array_equal(ref[k],new[k])
        flags,dig,circ=make()
        with np.load(DATA/'curve.npz') as ref:
            assert np.array_equal(flags,ref['flags'])
        assert summarize(flags,dig,circ)==read(DATA/'curve.json')
        print("Every posterior loss, decision flag, digest and result agreed.",flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resample',action='store_true')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        os.environ["MPLCONFIGDIR"]=str(Path(td)/'mpl')
        replay(Path(td),args.resample)
