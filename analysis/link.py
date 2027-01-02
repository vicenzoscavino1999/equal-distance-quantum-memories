"""Matching at 24 bits per round for the two patches in Table S4."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import surface_mc as mc

FILE = Path(__file__).with_suffix(".json")
N=500_000
PLAN=[(d,p,i,626120000+1000*d+p*10+i) for p,num in [(10,4),(15,1),(20,1)]
      for i in range(num) for d in (7,13)]


def simulate(args):
    d,p,i,seed=args
    h,g=d-1,24//(d-1)
    assert h*g==24 and mc.T==25 and mc.BATCH==500
    c,grid,raw=mc.memory(d=d,rate=p/10000)
    order,idx,decoder=mc.projected(c,grid,raw,h,g,1)
    assert decoder.num_detectors==600 and grid.shape==(26,h,(d+1)//2)
    sampler=c.compile_detector_sampler(seed=seed)
    k=0
    digest=hashlib.sha256()
    for j in range(0,N,mc.BATCH):
        x,y=sampler.sample(mc.BATCH,separate_observables=True)
        digest.update(np.packbits(x,axis=1).tobytes())
        digest.update(np.packbits(y[:,0]).tobytes())
        a=np.bitwise_xor.reduceat(x[:,order],idx,axis=1,dtype=np.uint8)
        if not j:
            z=x[:,grid]
            t=z.copy() if d==7 else np.stack([np.bitwise_xor.reduce(z[:,:,:,:4],axis=3),np.bitwise_xor.reduce(z[:,:,:,4:],axis=3)],axis=3)
            t[:,-2]^=t[:,-1]
            assert np.array_equal(a,t[:,:-1].reshape(mc.BATCH,600))
        k+=int((decoder.decode_batch(np.ascontiguousarray(a))[:,0]!=y[:,0]).sum())
    result=dict(d=d,h=h,g=g,p=p,batch=i,k=k,n=N,seed=seed,raw_sha256=digest.hexdigest(),circuit_sha256=hashlib.sha256(str(c).encode()).hexdigest())
    return result


def aggregate(samples):
    assert [(z["d"],z["p"],z["batch"],z["seed"]) for z in samples]==PLAN
    assert len({z["seed"] for z in samples})==len(PLAN)
    assert len({z["raw_sha256"] for z in samples})==len(PLAN)
    for x in samples:
        assert x["n"]==N and x["h"]*x["g"]==24 and x["h"]+1==x["d"]
    rates=[]
    for p in (10,15,20):
        for d in (7,13):
            sel=[x for x in samples if (x["p"],x["d"])==(p,d)]
            assert len({x["circuit_sha256"] for x in sel})==1
            counts=mc.outcome(sum(x["k"] for x in sel),sum(x["n"] for x in sel))
            z=sel[0]
            rates.append(dict(noise=p/10000,d=d,h=z["h"],g=z["g"],**counts))
    assert sum(x["n"] for x in rates)==6_000_000
    assert all((a["risk"]>b["risk"])==(a["noise"]==.001)
               for a,b in zip(rates[::2],rates[1::2]))
    return dict(rounds=25,rank=600,seed_block=N,batch=mc.BATCH,p_unit=1e-4,
                simulations=samples,rates=rates)


def verified(resample=False):
    data=json.loads(FILE.read_bytes())
    if resample:
        with ProcessPoolExecutor(max_workers=4) as pool:
            samples=list(pool.map(simulate,PLAN))
    else:
        samples=data["simulations"]
    assert aggregate(samples)==data
    return data


def typeset(z):
    rows=z["rates"]
    values=dict(linkFull=rows[1]["d"],linkSmall=rows[0]["d"],mcRowRank=z["rank"],
                linkTotal=mc.number(sum(e["n"] for e in rows)))
    table=[]
    for i,a in enumerate(rows):
        tag=["Low","Mid","High"][i//2]
        pct=f'{a["noise"]*100:.2f}'
        err=f'{100*a["risk"]:.4g}'
        values["link"+tag]=pct
        values["link"+tag+("A" if i%2==0 else "B")]=err
        lo,hi=a["interval"]
        table.append(" & ".join([pct,str(a["d"]),str(a["h"]),str(a["g"]),mc.number(a["n"]),
                         mc.number(a["fail"]),err,f"[{100*lo:.4g}, {100*hi:.4g}]"])+r"\\")
    return values,{"si_link_mc.tex":"\n".join(table)+"\n"}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to check the finite design.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Also repeat all circuit shots.")
    verified(parser.parse_args().check)
    print("Verified the patch controls and the circuit comparison in Table S4.")
