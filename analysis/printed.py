"""Check numerical rows set directly in TeX, including the direction of bounds."""
from pathlib import Path
from fractions import Fraction
import json
import math
import re

A=Path(__file__).resolve().parent
def read(name):
    return json.loads((A/(name+'.json')).read_bytes())

def require(line,text):
    assert text.count(line)==1,line

def six_groups(main,si):
    # The six module independently reconstructs these limits from integer counts.
    strip={r['d']:r for r in read('six/panel')['bounds']}
    switch={r['d']:r for r in read('six/switch')['bounds']}
    assert [d for d in strip if strip[d]['P_min']>strip[d]['Q_max']]==list(range(37,122,12))
    assert [d for d in switch if switch[d]['gap_min']>0]==list(range(49,122,12))
    r,m=strip[121],switch[121]
    den=10**6
    D,U=Fraction(r['D_max'],den),Fraction(m['M_max'],den)
    ratio=D/(1-2*U)**2
    assert 1-ratio>Fraction(m['discard_min'],den)>Fraction(98,100)
    require(rf"1-\frac{{{float(D):.6f}}}{{(1-2\cdot{float(U):.6f})^2}}\ >\ {m['discard_min']/den:.6f}",si)
    pct=lambda v:f'{v//100}.{v%100:02d}'
    lo,mid,hi=r['P_min']//100,(m['M_max']+99)//100,(r['Q_max']+99)//100
    require(rf"at least \({pct(lo)}\%\) for \(P\), at most \({pct(mid)}\%\) for \(M_6\) and at most \({pct(hi)}\%\) for \(Q_6\)",main)
    finite=main.split(r'\textit{Six groups on finite patches.}')[1].split(r'\textit{If the patch size can change.}')[0]
    require(r"more than \(98\%\) of shots",finite)
    # A lower bound for P minus an upper bound for M, before display rounding.
    gap=r['P_min']-m['M_max']
    assert gap==m['gap_min'] and gap>415800
    require('exceeds '+rf'\({pct(gap//100)}\) percentage points',finite)
    require(f"{r['P_min']/den:.6f}-{m['M_max']/den:.6f}={gap/den:.6f}",si)
    keep=(ratio*den).__ceil__()
    # Attempts per kept shot are 1/q.
    assert den//keep==97
    require('at least 97 attempts per kept shot',main)
    require(rf"\(\mathcal D\le{float(D):.6f}\) and \(R_{{M_6}}(1)\le{float(U):.6f}\) give \(q\le{keep/den:.6f}\)",main)
    # 30 one-sided limits with tail 1/20000 each.
    assert 1-Fraction(30,20000)>Fraction(998,1000)
    for text in (main,si):assert r'99.8\%' in text


def grid(main,si):
    """Figure 2 and Table S2. Recompute the displayed precision from the archived rows."""
    rs=read('six/tolerance')['results']
    pilot={r['d']:r['x']/1e6 for r in read('six/grid') if r['stage']==1}
    assert len(rs)==len(pilot)==9
    for row in rs:
        d=row['d']
        est,lo,hi=row['gain']
        bounds=f"[{math.floor(100*lo)/100:.2f}, {math.ceil(100*hi)/100:.2f}]"
        fields=[str(d),f"{pilot[d]:.3f}",str(row['g']),f"{row['p'][0]:.4f}",f"{row['m'][0]:.4f}",
                f"{est:.2f}",bounds,f"{row['m_opt_lo']:.4f}",f"{row['p_opt_hi']:.4f}"]
        require('&'.join(fields)+r'\\',si)
    assert Fraction(rs[-1]['gain_opt_min'])==Fraction(199,117)>Fraction(17,10)
    require(r'199/117>1.70',si)
    require(r'over 70\% more noise at 10\% logical error',main.split(r'\end{abstract}')[0])
    require(r'0.1194/0.0702',main)
    require(r'estimated tolerance ratio of \(2.80\)',main)
    assert Fraction(763,10000)<122*Fraction(63,100000)<Fraction(78,1000)
    require(r'At distance 121 and 0.063\% circuit noise',main)


def check():
    si=(A.parent/'prl_supplement.tex').read_text('utf8')
    main=(A.parent/'prl_main.tex').read_text('utf8')
    six_groups(main,si)
    grid(main,si)
    assert r'Table~S2' in main and r'Table~S4' in main
    assert r'\label{tab:grid}' in si and r'\label{tab:six}' in si
    assert r'Theorem~S2' in main and r'\label{sec:stability}' in si


if __name__=='__main__':
    check()
