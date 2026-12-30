"""Check backwards propagation and final readout against Stim as an independent forward specification."""
import math,collections,subprocess
from pathlib import Path
import stim
def compare(d,T,signals):
    p=0.002
    c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=T,
        after_reset_flip_probability=p,before_measure_flip_probability=p,
        before_round_data_depolarization=p,after_clifford_depolarization=p)
    coords=c.get_detector_coordinates()
    exp=collections.Counter()
    for op in c.detector_error_model(decompose_errors=False).flattened():
        if op.type!='error':continue
        mask=set()
        for z in op.targets_copy():
            if z.is_logical_observable_id():
                mask.symmetric_difference_update([0])
            elif z.is_relative_detector_id():
                x,y,t=map(int,coords[z.val])
                if not (x+y)%4:
                    v=2+((min(t,T-1))*(d-1)+y//2-1)*((d+1)//2)+x//4
                    mask.symmetric_difference_update([v])
            else:raise ValueError
        if not mask: continue
        if len(mask)==1:mask.add(1)
        assert len(mask)==2
        exp[tuple(sorted(mask))]-=math.log1p(-2*op.args_copy()[0])
    tau=[-math.log1p(-2*p),-.5*math.log1p(-4*p/3),-.125*math.log1p(-16*p/15)]
    computed={(u,v):sum(x*y for x,y in zip(tau,a)) for u,v,*a in signals}
    assert exp.keys()==computed.keys()
    err=max(abs(exp[e]-computed[e]) for e in exp)
    assert err<1e-12
    return len(exp),err
def verify(exe):
    values=[(3,3,2),(5,2,2),(7,7,3),(9,4,4),(13,5,6),(15,3,5),(25,3,6)]
    sizes=[(d,4,24) for d in list(range(481,529,2))+[529,719,721,723,743,745,767,769]]
    sizes+=[(d,d,6) for d in (13,25,37,49,61,73,85)]+[(d,d,24) for d in (49,73,95,97)]
    args='\n'.join(f'{d} {t} {g} {int((d,t,g) in values)}' for d,t,g in values+sizes)
    records=subprocess.check_output([str(exe)],input=args,text=True).splitlines()
    signals=[];cases=[];observations=[]
    for line in records:
        if not line.startswith('case'):
            signals.append(list(map(int,line.split())))
        else:
            d,t,g,num,f,s=map(int,line.split()[1:])
            cases.append((d,t,g,num,f,s))
            if signals:
                observations.append(compare(d,t,signals))
                signals=[]
    assert len(observations)==len(values) and len(cases)==len(values)+len(sizes)
    return dict(geometries=len(cases),whole_rounds=sum(d==t for d,t,*_ in cases),
                intermediate_4rounds=sum(d>=481 for d,t,*_ in cases),
                incident_P=sum(x[-2] for x in cases),incident_Q=sum(x[-1] for x in cases),
                stim_cases=len(values),stim_signatures=sum(x[0] for x in observations),
                max_abs_error=max(x[1] for x in observations))
