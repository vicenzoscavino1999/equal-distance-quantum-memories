"""Exploratory extension. Same confidence bound, deterministic single-rival lower bounds."""
from bb import *
def scan():
    from pick import select
    s,rows=select()
    assert s==json.loads((ROOT/'selection.json').read_bytes())
    rates=[scene(j)[-1] for j in range(3)]
    bounds0=json.loads((ROOT/'bb.json').read_bytes())['results']
    thresholds=[F(item['upper_good']) for item in bounds0]
    d,H,L,K,G,_=scene(0)
    rng=np.random.default_rng(29004317)
    items={r[0] for r in rows};seen=set()
    results=[];counts=Counter();rank=Counter()
    for i in range(8192):
        g=B.canonical(rng.permutation(72).reshape(36,2))
        if i not in items:continue
        u=B.layoutinfo(H,L,g)
        rank[str(u['rank_M'])]+=1
        assert u['extra_logical_rank']==12
        if u['rank_M']!=144:continue
        assert u['effective_space'] not in seen
        seen.add(u['effective_space'])
        cols=signatures(H,L,g);cl=rivals(cols)
        # The independent single-fault contribution after all other coordinates are disclosed.
        idx=[h for a in cl.values() for h in a]
        res=[]
        for j,r in enumerate(rates):
            z=math.prod(D-r[h]for h in idx)
            loss=0
            for a in cl.values():
                label=Counter()
                for h in a:label[cols[h]&4095]+=z//(D-r[h])*r[h]
                loss+=sum(label.values())-max(label.values())
            bound=F(loss,D**len(idx))
            if bound>thresholds[j]:counts[str(P[j])]+=1
            if i==s['primary'][1]:
                assert int(bound*10**12)==bounds0[j]['lower_bad']['floor_lower_1e12'][0]
            res.append(int(bound*10**12))
        results.append([i,len(idx),*res])
    return dict(eligible=len(results),rank=rank,eliminated={str(p):counts[str(p)] for p in P},
                order=[str(p)for p in P],rows_index_numchannels_floor1e12=results)
