"""Geometry used by the seeded surface controls."""
from collections import defaultdict, deque

def intervals(d,cuts):
    """A vertical edge bundle is the intersection of two staggered data intervals."""
    rows=[[(0,d,-1)]]
    ident=0
    for i,cut in enumerate(cuts):
        ends=[0,*(2*j-(i%2) for j in cut),d]
        assert all(l<r for l,r in zip(ends,ends[1:]))
        rows.append([(l,r,ident+j) for j,(l,r) in enumerate(zip(ends,ends[1:]))])
        ident+=len(ends)-1
    rows.append([(0,d,-2)])
    nbr=defaultdict(dict)
    for up,down in zip(rows,rows[1:]):
        mass=0
        for l,r,u in up:
            for a,b,v in down:
                k=min(r,b)-max(l,a)
                if k>0:
                    assert u not in nbr[v]
                    nbr[u][v]=nbr[v][u]=k
                    mass+=k
        assert mass==d
    dist={-2:0}
    queue=deque([-2])
    while queue:
        u=queue.popleft()
        for v in nbr[u]:
            if v not in dist:
                dist[v]=dist[u]+1
                queue.append(v)
    assert len(dist)==ident+2 and dist[-1]==len(cuts)+1
    return nbr
