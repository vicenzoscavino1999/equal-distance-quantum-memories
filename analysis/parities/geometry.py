from physical import *
def model(milli=1):
    c,d=B.model(144,milli)
    mult=physical(c,d,milli/1000)
    B.physical(c,d,milli/1000)
    H=d.H_csc.toarray();L=d.obs_matrix
    K=[]
    for i,row in enumerate(d.mech_dets):
        j=sum(1<<int(r) for r in row)|(int(d.mech_obs[i])<<d.num_detectors)
        m=mult[j];K.append((m[1],m[2],m[4]))
    assert len(set(B.ints(np.vstack((L,H)).T)))==len(K)==2304
    return c,d,H,L,K
def slopes(K):return [15*a+5*b+c for a,b,c in K]
def signatures(H,L,groups):
    return B.ints(np.vstack((L,B.project(H,groups))).T)
def rivals(cols):
    seen={};cl={}
    for i,u in enumerate(cols):
        y=u>>12
        j=seen.setdefault(y,i)
        if i!=j:cl.setdefault(y,[j]).append(i)
    return {y:idx for y,idx in cl.items() if len(set(cols[i] for i in idx))>1}
def metrics(cols,k):
    if any(0<u<4096 for u in cols):return None
    cl=rivals(cols)
    if not cl:return None
    cost=0
    for idx in cl.values():
        v=defaultdict(int)
        for i in idx:v[cols[i]]+=k[i]
        cost+=sum(v.values())-max(v.values())
    return (cost,)
