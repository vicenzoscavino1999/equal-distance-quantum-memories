"""Projected graphs, observations and matching for the two 48-bit layouts."""
from pathlib import Path
import sys, os, time, json, math, ctypes as c
import numpy as np
import pymatching as pm
H=Path(__file__).resolve().parent
rounds=H.parent/'rounds'
sys.path[:0]=[str(rounds/'estimates'),str(rounds/'base')]
import physical as ph
S=ph.S
layouts={'A':[2]*24,'B':[4]*12,'P':[1]*24}
def graph(label):
    file=H/(label+'graph.npz')
    if not file.is_file():
        ed=ph.endpoints(ph.direct())
        for k,layout in layouts.items():
            x=ph.compress(ed,layout)
            assert ph.stats(x,25*sum(layout))[0]==len(layout)+1
            np.savez(H/(k+'graph.npz'),uv=np.array(list(x),np.int32),rate=np.array([ph.rate(z) for z in x.values()],np.uint64))
    z=np.load(file)
    return z['uv'],z['rate']
def record(uv,x):
    n=int(uv.max()+1);z=np.zeros((len(x),n+2),np.uint8)
    i,j=np.nonzero(x)
    for pt in uv.T:np.bitwise_xor.at(z,(i,pt[j]),1)
    return z
def decoder(uv,p):
    G=pm.Matching()
    for (a,b),t in sorted(zip(uv,p),key=lambda z:(max(-1,z[0][0]),z[0][1])):
        w=math.log((S-int(t))/int(t))
        if a<0:G.add_boundary_edge(int(b),weight=w,fault_ids={0} if a==-2 else set())
        else:G.add_edge(int(a),int(b),weight=w)
    return G
