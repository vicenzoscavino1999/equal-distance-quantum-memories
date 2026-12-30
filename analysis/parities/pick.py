from geometry import *
import json
def select():
    c,d,H,L,K=model();k=slopes(K)
    rng=np.random.default_rng(29004317)
    rows=[];layouts={}
    for i in range(8192):
        gg=B.canonical(rng.permutation(72).reshape(36,2))
        stats=metrics(signatures(H,L,gg),k)
        if stats:
            rows.append([i,*stats]);layouts[i]=gg
    # Only the chosen maps enter the experiment.
    eligible={}
    def valid(i):
        if i not in eligible:
            meta=B.layoutinfo(H,L,layouts[i])
            eligible[i]=meta if (meta['rank_M'],meta['extra_logical_rank'])==(144,12) else False
        return eligible[i]
    low,high=[next(i for i,v in sorted(rows,key=lambda e:sign*e[1]) if valid(i)) for sign in (1,-1)]
    stats={row[0]:row[1] for row in rows}
    sub={str(i):dict(candidate=valid(i),coefficient_times_15=stats[i]) for i in (low,high)}
    assert len({w['candidate']['effective_space'] for w in sub.values()})==2
    assert all(w['candidate']['extra_logical_rank']==12 for w in sub.values())
    return dict(seeds=[29004317],n=8192,distance2=len(rows),primary=[low,high],maps=sub),rows
