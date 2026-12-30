"""Check the last-slice hypothesis in the full, folded Z-detector circuit."""
from collections import Counter
import json,sys
from pathlib import Path
import networkx as nx
import geometry_controls as gc

def verify():
    raw=gc.model(25,24,13)
    n=25*312
    unit=(1<<n)
    assert gc.distance(raw,n)==25
    G=nx.Graph()
    row=Counter()
    for (op,key),multiplicity in raw.items():
        assert op in (1,4,16) and multiplicity>0
        lab=key>>n
        w=key&(unit-1)
        t=w
        combined=0
        while t:
            z=t&-t;t-=z
            pos=z.bit_length()-1
            combined^=1<<(pos//13)
        if combined or lab:row[op,combined|(lab<<600)]+=multiplicity
        if w&((1<<(n-312))-1):continue
        loc=w>>(n-312)
        ends=[i for i in range(312) if (loc>>i)&1]
        if len(ends)==1:ends.append(-2 if lab else -1)
        else:assert len(ends)==2 and lab==0
        G.add_edge(*ends)
    assert row==gc.model(25,24,1) and gc.distance(row,600)==25
    a=nx.single_source_shortest_path_length(G,-2)
    b=nx.single_source_shortest_path_length(G,-1)
    assert len(G)==314 and a[-1]==25 and len(a)==len(b)==314
    assert all(a[i]==1+i//13 and a[i]+b[i]==25 for i in range(312))
    sub=[G.subgraph(range(13*j,13*j+13)) for j in range(24)]
    assert all(nx.is_connected(g) for g in sub)
    return dict(vertices=len(G),edges=G.size(),on_paths=312,connected_layers=len(sub),
                within_layer_edges=[g.size() for g in sub],raw_distance=25,whole_layers_distance=25)
if __name__=="__main__":
    obj=verify()
    print(obj)
    (Path(sys.argv[1])/'rigidity.json').write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
