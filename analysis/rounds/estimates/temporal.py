"""Check the structural hypotheses for a family of non-repeated maps."""
from physical import *
def verify():
    ed=endpoints(direct())
    assert stats(ed,7800)[0]==25
    # All detectors have a path to a boundary. The restricted incidence
    # columns span all 7800 bits. Verify the inputs are physical signatures.
    last=Counter()
    early=Counter()
    crossing=Counter()
    first_slice=set()
    final=set()
    for i,j in ed:
        a=0 if i==-2 else 25 if i==-1 else 1+(i%312)//13
        b=1+(j%312)//13
        assert abs(a-b)<=1
        if a!=b:crossing[max(a,b)]+=1
        if max(a,b)==24:
            assert min(a,b)>=23
        if a==b==24 and i//312==j//312:
            (last if j//312==24 else early)[j//312]+=1
        if i//312==j//312==24 and a==b==24:final.add((i%13,j%13))
        if i//312==j//312==0 and a==b==24:first_slice.add((i%13,j%13))
    assert len(crossing)==25
    assert not early and not first_slice
    assert final==set((k,k+1) for k in range(12))
    # Explicit 24-fault upper witness if the same singleton change is used on the last slice.
    # The summed signature has mark 1, raw endpoints at layer 23 and a pair in layer 24.
    q=24*312
    E={(i-q if i>=0 else i,j-q) for i,j in ed if j>=q and (i<0 or i>=q)}
    _,d,_=stats(E,312)
    stop=22*13
    assert d[stop]==23
    v=stop;h=[]
    while v!=-2:
        w=next(a if v==b else b for a,b in E if v in (a,b) and d[a if v==b else b]==d[v]-1)
        h.append((min(v,w),max(v,w)));v=w
    h.append((310,311))
    assert len(h)==24 and all(e in E for e in h)
    def image(i):
        if i<0:return (1<<24) if i==-2 else 0
        return (1<<(i//13))^((1<<22) if i==311 else 0)
    code=0
    for i,j in h:code^=image(i)^image(j)
    assert code==1<<24
    return dict(whole_distance=25,early_internal_touch=dict(early),last_internal_touch=dict(last),
          first_23_cost_min=23,early_families_per_slice=2**12,family_log2_size=12*24,
          last_slice_example=h)
if __name__=='__main__':
    d=verify();save('temporal_result',d);print(d)
