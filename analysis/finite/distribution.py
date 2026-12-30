"""Full-retention counts for Fig. 2 from the original packed Kunlun records."""
from collections import Counter
import sys
import json
from pathlib import Path
import numpy as np
from record_risk import kunlun_model,model_data,raw,here

def census(b):
    J,D=kunlun_model.raw_law(kunlun_model.columns(b))
    obs=raw(b)
    cs=kunlun_model.columns(b)
    kernels,refine,L,geom=kunlun_model.geo(b,cs)
    assert geom['kernels_sha256']==model_data[b]['geometry']['kernels_sha256']
    candidates=sorted(set(kernels)|set(refine))
    # Use the same integer lower masses as in the kernel census. The file counts do not enter
    # choosing the model modal label or ordering the nominal posterior risks.
    lower=(J>>(D.bit_length()-1-62)).astype(np.int64)
    tally=np.bincount(obs,minlength=262144).reshape(64,4096).T.copy()
    ids=np.arange(4096)
    failures=[]
    for start in range(0,len(candidates),16):
        group=candidates[start:start+16]
        h=len(group)
        piv=np.asarray([sum(1<<(x.bit_length()-1) for x in K) for K in group])
        reps=np.where((piv[:,None]&ids)==0)[1].reshape(h,128)
        indices=reps[:,:,None]^np.array([kunlun_model.span(K) for K in group],dtype=np.int32)[:,None]
        joint=np.zeros((h,128,64),dtype=np.int64)
        for i in range(32):joint+=lower[indices[:,:,i]]
        weight=joint.sum(axis=2)
        assert np.all(weight.sum(axis=1)==kunlun_model.D0-model_data[b]['screen']['deficit'])
        lab=joint.argmax(axis=2)
        winner=joint.max(axis=2)
        joint[np.arange(h)[:,None],np.arange(128)[None,:],lab]=-1
        assert (winner-joint.max(axis=2)).min()>32
        failures.extend((len(obs)-tally[indices,lab[:,:,None]].sum(axis=(1,2))).tolist())

    counts=dict(zip(candidates,failures,strict=True))
    # Eight kernels belong to both families in Z. Each family gets its own denominator.
    ext=[counts[k] for k in refine]
    d3=[counts[k] for k in kernels]
    archived=json.loads((here/'record_risk.json').read_bytes())[b]
    fam=archived["census"]["family"]
    assert len(obs)==archived["n"] and len(d3)==archived["census"]["n"]
    assert len(ext)==63 and len(set(kernels)&set(refine))==fam['shared_kernels']
    assert min(d3)==fam["best_distance_three"] and max(ext)==fam["worst_extension"]
    assert sum(v<min(d3) for v in ext)==fam["better_at_full"]
    return dict(shots=len(obs),extensions=sorted(Counter(ext).items()),
                distance_three=sorted(Counter(d3).items()))

if __name__=='__main__':
    results={b:census(b) for b in 'XZ'}
    data=(json.dumps(results,separators=(',',':'))+chr(10)).encode('ascii')
    if len(sys.argv)==3 and sys.argv[1]=='--output':
        with open(sys.argv[2],'xb') as f:f.write(data)
    else:
        assert len(sys.argv)==1 and (here/'counts.json').read_bytes()==data
    print('Both full-retention distributions verified.')
