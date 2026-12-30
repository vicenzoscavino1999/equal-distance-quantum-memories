"""Compile, check and optionally replay the two fixed samples in the extracted folder."""
from pathlib import Path
from hashlib import sha256
import json,sys,os,subprocess,shutil
home=Path(__file__).resolve().parent
os.chdir(home)
for line in Path('SHA256SUMS').read_text().splitlines():
    h,name=line.split('  ',1)
    assert sha256(Path(name).read_bytes()).hexdigest()==h,name
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
vc=Path(os.environ.get('VCVARS64',r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'))
assert vc.is_file()
subprocess.run(f'call "{vc}" >nul && cl /nologo /std:c++20 /EHsc /O2 /fp:precise /openmp /LD walk.cpp /link /OUT:walk.dll',shell=True,check=True)
def call(script):
    subprocess.run([sys.executable,'-B',script+'.py'],check=True)
call('exact')
if '--full' in sys.argv:call('confirm')
else:
    for f in ['result.json','bridge_A_131072_65536_4825614093766.npz','testB.npy']:
        shutil.copyfile(Path('reference')/f,f)
call('crosscheck')
import numpy as np
ref=Path('reference')
def data(p):return json.loads(p.read_text())
for f in ['checks.json','exact.json']:
    assert data(ref/f)==data(Path(f)),f
a,b=data(ref/'result.json'),data(Path('result.json'))
for z in ['A','B']:
    a[z].pop('seconds');b[z].pop('seconds')
    assert a[z]==b[z]
assert a['decision']==b['decision']
f='bridge_A_131072_65536_4825614093766.npz'
u,v=np.load(ref/f),np.load(f)
assert set(u.files)==set(v.files)
for name in u.files:assert np.array_equal(u[name],v[name]),name
assert np.array_equal(np.load(ref/'testB.npy'),np.load('testB.npy'))
print('Full replay OK' if '--full' in sys.argv else 'Reference checks OK',a['decision'])

