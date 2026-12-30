"""Numbers displayed in the comparisons between parity maps."""
import json
from fractions import Fraction as F
from pathlib import Path
import math


ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_bytes())
def fmt(value,upper=False):
    r=(math.ceil if upper else math.floor)(F(value)*1000)
    return f'{r//1000}.{r%1000:03d}'
def rows():
    result=read('bb.json')['results']
    rows=[]
    vals={}
    for r in sorted(result,key=lambda x:F(x['p'])):
        n,m=r['errors']
        p=F(r['p'])
        low=F(r['lower_bad']['floor_lower_1e12'][-1],10**12)
        high=F(r['upper_good'])
        if p==F(1,1000):
            vals['bbLo']=fmt(100*low)
            vals['bbHi']=fmt(100*high,True)
        rows.append(f'{float(100*p):.2f} & {n:,} & {m:,} & {fmt(100*high,True)} & {fmt(100*low)}'+r'\\'+'\n')
    return vals,{'si_bb.tex':''.join(rows)}
if __name__=='__main__':
    print(json.dumps(rows()))
