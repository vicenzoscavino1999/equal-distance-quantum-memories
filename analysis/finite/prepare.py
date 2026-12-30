"""Reconstruct projected Kunlun records locally from SHA-256 pinned files.
This check is optional when using the included 18-bit records.
"""
from pathlib import Path
from hashlib import sha256
import pickle, argparse, json
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parent
class Data(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n) not in {('numpy.core.multiarray','_reconstruct'),('numpy','ndarray'),
          ('numpy','dtype'),('numpy.core.multiarray','scalar'),('scipy.sparse._coo','coo_matrix')}:
            raise ValueError('Unexpected type')
        return super().find_class(m,n)
def read(f,h):
    p=Path(f)
    assert sha256(p.read_bytes()).hexdigest()==h
    if p.suffix=='.mat':
        return loadmat(p,simplify_cells=True)
    with p.open('rb') as fd:return Data(fd).load()
def bits(x):
    x=np.asarray(x)
    assert np.all((x==0)|(x==1))
    return x.astype(np.uint32)
def word(x):
    return (bits(x) @ (1<<np.arange(x.shape[1],dtype=np.uint32))).astype('<u4')
def make(raw):
    src=json.loads((ROOT/'sources.json').read_bytes())
    model=json.loads((ROOT/'inputs.json').read_bytes())
    for b in 'XZ':
        ref=src[b]
        pars,mat,r=(read(raw/n,h)for n,h in ref['source_hashes'].items())
        assert r['cycle_num']==mat['num_cycles']==1 and len(r['random_initial_state'])==2
        lower=b.lower()
        ancilla_ids='013467' if b=='X' else '012678'
        qubits=['q_'+side+str(j) for side in ('L','R') for j in range(9)]
        H,L=(bits(pars[j+lower]) for j in ('h','l'))
        assert H.shape==L.shape==(6,18)
        cols=bits(pars['H'+b+'_1'].toarray()).T
        assert ref['source_hashes'][model['model_file']]==model['raw_source_sha256']
        p=pars['channel_probs'+b+'_1']
        assert len(cols)==len(p)==79
        assert sorted([np.flatnonzero(c[:12]).tolist(),int(word(c[None,12:])[0]),float(prob).hex(),j]
                       for j,(c,prob) in enumerate(zip(cols,p)) if c.any())==model[b]
        ev=mat['dict_cycle_'+lower+'_devents']
        n=int(mat['num_instance_'+lower])
        assert n==sum(ref['groups'])
        out=[]
        start=0
        for i,x in enumerate(r['random_initial_state']):
            nrow=ref['groups'][i]
            initial=bits([x[q] for q in qubits])
            final=bits([r['final_cycle_states'][q][i] for q in qubits]).T
            a=bits([r['states']['cycle_1']['q_'+b+j][i] for j in ancilla_ids]).T
            assert final.shape==(nrow,18)
            u=a^((H@initial)&1)
            v=a^((final@H.T)&1)
            assert np.array_equal(u,ev['cycle_1'][start:start+nrow])
            assert np.array_equal(v,ev['final'][start:start+nrow])
            assert np.array_equal(u^v,((final^initial)@H.T)&1)
            y=((final^initial)@L.T)&1
            out.append(word(u)+(word(v)<<6)+(word(y)<<12))
            start+=nrow
        rows=np.concatenate(out).astype('<u4')
        assert len(rows)==n and sha256(rows.tobytes()).hexdigest()==ref['joint_rows_sha256']
        path=ROOT/(b+'.bin')
        if path.exists():assert path.read_bytes()==rows.tobytes()
        else:
            with path.open('xb') as f:f.write(rows.tobytes())
        print('Rows and detector arrays agree',b,n,ref['groups'],ref['joint_rows_sha256'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    ap=argparse.ArgumentParser()
    ap.add_argument('raw',type=Path,help='Parent of the 18_6_3 directory')
    opts=ap.parse_args()
    make(opts.raw)
