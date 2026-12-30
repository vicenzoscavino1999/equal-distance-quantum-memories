from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import combinations
import bicycle as B
import numpy as np

import stim
def physical(c,d,p):
    """Independently back-propagate detector and observable sensitivities."""
    clean=stim.Circuit()
    positions=[]
    for op in c.flattened():
        if op.name in ('DEPOLARIZE1','DEPOLARIZE2','X_ERROR','Z_ERROR'):
            assert op.gate_args_copy()==[p]
            clean.append('TICK')
            positions.append((op.name,[j.value for j in op.targets_copy()]))
        elif op.name!='TICK':
            assert op.name in ('CX','R','RX','M','MX','DETECTOR','OBSERVABLE_INCLUDE')
            clean.append(op)
    # The noiseless record is deterministic after linear conversion.
    assert not any(e.type=='error' for e in clean.detector_error_model().flattened())
    m=c.num_detectors
    signs=[defaultdict(int) for _ in positions]
    regions=clean.detecting_regions()
    assert len(regions)==m+12
    for key,region in regions.items():
        mask=1<<(key.val+(m if key.is_logical_observable_id() else 0))
        for t,P in region.items():
            x,z=P.to_numpy()
            for j in np.flatnonzero(z):signs[t][int(j),0]|=mask
            for j in np.flatnonzero(x):signs[t][int(j),1]|=mask
    multiplicities=defaultdict(Counter)
    loc=Counter()
    for (name,targets),sgn in zip(positions,signs,strict=True):
        step=2 if name=='DEPOLARIZE2' else 1
        assert len(targets)%step==0
        for i in range(0,len(targets),step):
            loc[name]+=1
            if name.endswith('_ERROR'):
                gens=[sgn[targets[i],int(name=='Z_ERROR')]]
            else:
                gens=[sgn[j,k] for j in targets[i:i+step] for k in [0,1]]
            # Keep repeated images of distinct physical Pauli alternatives.
            images=[0]
            for g in gens: images+=[a^g for a in images]
            for u in images:
                if u:multiplicities[u][len(gens)]+=1
    joint={sum(1<<int(j) for j in det)|(int(l)<<m):float(a)
           for det,l,a in zip(d.mech_dets,d.mech_obs,d.probs,strict=True)}
    assert len(joint)==d.num_mechanisms and joint.keys()==multiplicities.keys()
    return multiplicities

