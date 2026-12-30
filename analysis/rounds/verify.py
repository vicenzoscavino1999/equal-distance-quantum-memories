"""Run from an extracted copy. Original data and scripts are never overwritten."""
from pathlib import Path
import os,sys,shutil,subprocess,json,hashlib,tempfile,zipfile,argparse
R=Path(__file__).resolve().parent
N=R/'estimates'
if not __debug__:raise SystemExit('Disable -O to run the checks.')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--full',action='store_true',help='also regenerate all simulated data (MSVC x64)')
    x=a.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);base=p/'base';w=p/'estimates'
        shutil.copytree(R/'base',base)
        shutil.copytree(N,w)
        os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        def run(script,checklist):
            subprocess.run([sys.executable,'-B',script+'.py'],cwd=w,check=True)
            for name in checklist:
                assert json.loads((w/name).read_text())==json.loads((N/name).read_text()),name
            print(script,'OK',flush=True)
        run('physical',['physical_results.json'])
        run('temporal',['temporal_result.json'])
        run('algebra',['algebra_results.json'])
        if x.full:
            import numpy as np
            subprocess.run(['cl','/nologo','/O2','/arch:AVX2','/fp:strict','/std:c++20','/EHsc','/openmp','/LD','reverse.cpp','/Fe:reverse.dll'],cwd=w,check=True)
            run('reverse_test',['reverse_results.json'])
            run('match_fresh',[])
            run('order_test',['order_results.json'])
            for fname in ['match_fresh.npz','reverse_fresh.npz']:
                with np.load(w/fname) as m,np.load(N/fname) as n:
                    assert m.files==n.files and all(np.array_equal(m[t],n[t]) for t in n.files)
        run('statistics_test',['stats_initial.json','stats_independent.json'])
        print('OK: '+('full simulation' if x.full else 'archived samples'))
if __name__=='__main__':main()
