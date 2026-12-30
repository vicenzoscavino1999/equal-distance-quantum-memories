"""Generate independent draws for the four-rate comparison in S4."""
from bounds import *
root=Path(__file__).resolve().parent
design=root/'plan.json'
def run(which,dest):
    dest.mkdir(exist_ok=True)
    print('plan',hashlib.sha256(design.read_bytes()).hexdigest(),flush=True)
    for job in json.loads(design.read_bytes())['cases']:
        p=F(job['p'],100000)
        name=job[which]
        t=time.monotonic()
        out=dest/(which+str(job['p'])+'.npz')
        print('Start',which,name,float(p),flush=True)
        if which=='lower':
            z,sub=oracle(name,p,job['parts'],job['N'],job['seed'],threads=6,echo=True)
            np.savez_compressed(out,risk=z,components=sub)
            print('lower sample',name,float(p),len(z),z.mean(),z.std(),flush=True)
        else:
            z=matching(name,p,job['trials'],job['matchseed'])
            np.savez_compressed(out,errors=np.packbits(z),N=len(z))
            print('upper sample',name,float(p),len(z),int(z.sum()),z.mean(),flush=True)
        print('elapsed',round(time.monotonic()-t,3),'sha256',hashlib.sha256(z.tobytes()).hexdigest(),flush=True)
