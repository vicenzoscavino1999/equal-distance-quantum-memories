"""Read-only regeneration of the parity-map comparisons."""
from pathlib import Path
import json,time,sys,hashlib
from bb import B,ROOT
def check(name,val):
    f=ROOT/name
    assert json.loads(f.read_bytes())==json.loads(B.encode(val)),name
    print('OK',name,flush=True)
def main():
    import argparse
    arg=argparse.ArgumentParser()
    arg.add_argument('--resample',action='store_true')
    arg.add_argument('--workers',type=int,default=8)
    opts=arg.parse_args()
    if not __debug__:raise ValueError('Enable assertions')
    start=time.perf_counter()
    import fault_signatures,bb,screen
    check('fault_signatures.json',fault_signatures.confirm())
    check('screen.json',screen.scan())
    if opts.resample:
        check('bb.json',bb.main(opts.workers))
    else:
        data=json.loads((ROOT/'bb.json').read_bytes())
        check('bb.json',bb.collect(data['batches']))
        for j in range(3):
            assert list(bb.batch((j,0)))==data['batches'][j*8]
        print('OK three fresh blocks',flush=True)
    print('Verified in %.2f s'%(time.perf_counter()-start))
if __name__=='__main__':main()
