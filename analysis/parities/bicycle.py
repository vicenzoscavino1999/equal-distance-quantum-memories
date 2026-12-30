"""Circuit reduction, binary projections and the BP+OSD0 receiver."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import json, math, hashlib, itertools, time, sys
from collections import defaultdict, Counter
import numpy as np
import scipy.sparse as sp
from scipy.stats import beta
import stim
from ldpc import BpOsdDecoder
import codes

PATH=Path(__file__).resolve().parent
def digest(x):return hashlib.sha256(x).hexdigest()
def encode(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
def save(where,x):where.write_bytes(encode(x))
def cpm(k,n,alpha=.05):
    return [float(beta.ppf(alpha/2,k,n+1-k)) if k else 0.,
            float(beta.isf(alpha/2,k+1,n-k)) if k<n else 1.]

def model(n,milli):
    c=codes.bb_memory_circuit(n//12,3,milli/1000,True)
    d=codes.dem_to_data('BB'+str(n),c,decompose_errors=False)
    assert c.num_detectors==2*n and c.num_observables==12 and not d.silent_probs
    assert d.num_mechanisms==16*n
    return c,d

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
    # The exponents give the exact rate before evaluating it in binary64.
    arr=[]; delta=[]
    for u,C in sorted(multiplicities.items()):
        log_rho=(C[1]*math.log1p(-2*p)+C[2]*math.log1p(-4*p/3)/2+
                 C[4]*math.log1p(-16*p/15)/8)
        delta.append(abs(-math.expm1(log_rho)/2-joint[u]))
        arr.append([hex(u),C[1],C[2],C[4]])
    assert max(delta)<1e-13
    return dict(physical_locations=dict(loc),signature_multiplicities_sha256=digest(encode(arr)),
                largest_probability_residual=max(delta),num_channels=len(arr),
                degree=dict(sorted(Counter(map(len,d.mech_dets)).items())),
                circuit_sha256=digest(str(c).encode()),matrix_shape=[m+12,len(arr)])

def ints(rows):
    return [int.from_bytes(row,'little') for row in np.packbits(rows,axis=1,bitorder='little')]
def reduced(rows):
    piv={}
    for x in rows:
        while x:
            a=x.bit_length()-1
            if a in piv:x^=piv[a]
            else:
                piv[a]=x
                break
    # Remove lower pivots to obtain the unique row space.
    for i in sorted(piv):
        for k in piv:
            if k>i and (piv[k]>>i)&1:piv[k]^=piv[i]
    return [piv[k] for k in sorted(piv)]

def canonical(groups):
    return [list(t) for t in sorted(tuple(sorted(map(int,g))) for g in groups)]
def project(h,groups):
    n=h.shape[0]//4
    G=np.asarray(groups)
    assert sorted(G.ravel().tolist())==list(range(n))
    return np.bitwise_xor.reduce(h.reshape(4,n,-1)[:,G,:],axis=2).reshape(4*len(G),-1)
def layoutinfo(h,l,groups):
    M=project(h,groups)
    r=reduced(ints(M)); rank=len(r)
    return dict(groups=groups,bits_per_round=len(groups),final_bits=len(groups),bits=4*len(groups),
                rank_A=len(groups),rank_M=rank,extra_logical_rank=len(reduced(r+ints(l)))-rank,
                effective_space=digest(encode(list(map(hex,r)))))

BP=dict(max_iter=20,bp_method='minimum_sum',ms_scaling_factor=.75,
        schedule='parallel',omp_thread_count=1,osd_method='OSD_0',osd_order=0)
def projected_model(d,m):
    """Fuse identical JOINT signatures only. A zero-message column has zero hard decision."""
    cols=ints(np.vstack([d.obs_matrix,m]).T)
    logs=defaultdict(float)
    for c,p in zip(cols,d.probs,strict=True):
        if c:logs[c]+=math.log1p(-2*float(p))
    ordered=sorted(c for c in logs if c>>12)
    width=m.shape[0]+12
    mat=np.array([[(c>>i)&1 for c in ordered] for i in range(width)],dtype=np.uint8)
    probs=[-math.expm1(logs[c])/2 for c in ordered]
    assert all(0<p<.5 for p in probs)
    return sp.csc_matrix(mat[12:]),sp.csr_matrix(mat[:12]),probs,sum(c<4096 for c in logs)

def decode(d,groups,shots):
    m=project(d.H_csc.toarray(),groups)
    H,L,pi,unseen=projected_model(d,m)
    decoder=BpOsdDecoder(H,error_channel=pi,**BP)
    ys=np.ascontiguousarray(project(shots[:,:-12].T,groups).T)
    out=np.zeros((len(ys),12),np.uint8)
    nz=np.flatnonzero(ys.any(axis=1))
    osd=0
    start=time.perf_counter()
    for i in nz:
        e=decoder.decode(ys[i])
        osd+=not decoder.converge
        assert np.array_equal((H@e)&1,ys[i])
        out[i]=(L@e)&1
    wall=time.perf_counter()-start
    diff=out^shots[:,-12:]
    word=diff.any(axis=1)
    k=int(word.sum())
    stats=dict(word_errors=k,n=len(word),cp95=cpm(k,len(word)),bit_errors=int(diff.sum()),
               BP_to_OSD=int(osd),zero_message=len(word)-len(nz),
               channels_decoded=len(pi),silent_joint_channels=unseen,
               predictions_sha256=digest(np.packbits(out,bitorder='little').tobytes()))
    return word,stats,wall

def jump(cols,idx):
    # L is in the 12 least significant bits. Pivots there count the residual rank.
    base={}
    h=0
    for i in idx:
        v=cols[i]
        while v:
            j=v.bit_length()
            u=base.get(j)
            if u is None:
                base[j]=v
                h+=j<=12
                if h==12:return 12
                break
            v^=u
    return h

def distance(cols):
    # A collision with different logical images gives an invisible word.
    single={}
    for i,v in enumerate(cols):
        if v and not v>>12:return 1,[i]
        single.setdefault(v>>12,i)
    for i,v in enumerate(cols):
        j=single[v>>12]
        if v!=cols[j]:return 2,sorted((i,j))
    pair={}; four=None
    # Equal full columns may be removed from a shortest witness in pairs.
    for i,j in itertools.combinations(single.values(),2):
        v=cols[i]^cols[j]; a=v>>12
        if a in single and cols[single[a]]!=v:return 3,sorted((i,j,single[a]))
        if four is None:
            if a in pair:
                k,h=pair[a]
                if cols[k]^cols[h]!=v:four=sorted((k,h,i,j))
            else:pair[a]=(i,j)
    if four is not None:return 4,four
    return 5,None
