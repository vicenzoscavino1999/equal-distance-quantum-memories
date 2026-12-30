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

def width48(si):
    """Paired counts of the two 48-bit layouts in the circuit sample."""
    stim=read('surface_mc')['test']
    by_shape={(r['h'],r['g']):r for r in stim['rows'] if r['rank']==1200}
    assert set(by_shape)=={(24,2),(12,4)}
    a,b=by_shape[24,2],by_shape[12,4]
    assert (a['distance'],b['distance'])==(25,13) and a['n']==b['n']==50000
    paired=next(r for r in stim['comparisons'] if r['rank']==1200)
    x,y,n=a['fail'],b['fail'],a['n']
    assert x-y==paired['left_only']-paired['right_only']
    require(f"{x} and {y} failures",si)
    require(rf'\({100*x/n:.3f}\%\) to \({100*y/n:.3f}\%\) on {n:,}',si)
    require(rf'{100*(x-y)/n:.3f} percentage points ({100*(x-y)/x:.1f}\% relative)',si)
    print('48 bits per round: paired matching counts checked.')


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
    require(r"more than \(98\%\) of shots",main.split(r'\end{abstract}')[0])
    # A lower bound for P minus an upper bound for M, before display rounding.
    gap=r['P_min']-m['M_max']
    assert gap==m['gap_min'] and gap>415800
    require('exceeds '+rf'\({pct(gap//100)}\) percentage points',main.split(r'\end{abstract}')[0])
    require(f"{r['P_min']/den:.6f}-{m['M_max']/den:.6f}={gap/den:.6f}",si)
    keep=(ratio*den).__ceil__()
    # Attempts per kept shot are 1/q.
    assert den//keep==97
    require('at least 97 attempts per kept shot',main)
    require(rf"\(\mathcal D\le{float(D):.6f}\) and \(R_{{M_6}}(1)\le{float(U):.6f}\) give \(q\le{keep/den:.6f}\)",main)
    # 30 one-sided limits with tail 1/20000 each.
    assert 1-Fraction(30,20000)>Fraction(998,1000)
    for text in (main,si):assert r'99.8\%' in text
    print('Six-group readouts: seven and eight separated sizes and the d=121 bounds verified.')


def check():
    si=(A.parent/'prl_supplement.tex').read_text('utf8')
    main=(A.parent/'prl_main.tex').read_text('utf8')
    six_groups(main,si)
    kinds=[]
    for row in read("entropy/certificate")["detector_types"]:
        counts={(q,m):n for q,m,n in row["sites_q_m_count"]}
        kinds.append([row["multiplicity"]]+[counts.get(v,0) for v in [(2,1),(4,2),(16,4),(16,8)]])
    found=[]
    for s in si.split(r'\begin{tabular}{rrrrr@{\qquad\qquad}rrrrr}')[1].split(r'\end{tabular}')[0].splitlines():
        if re.match(r'^\d+ &',s):
            cells=list(map(int,re.findall(r'\d+',s)))
            found.extend([cells[:5]]+([cells[5:]] if len(cells)==10 else []))
    assert sorted(found)==sorted(kinds)
    a,b=read('entropy/results')['conditional']
    assert Fraction('1037.53678700775') <= Fraction(a) <= Fraction(b) <= Fraction('1037.53678700781')
    for x in ('1037.53678700775','1037.53678700781'):
        assert x in si
    stat=read('rounds/estimates/stats_independent')
    for value in [stat['U'],*stat['tau_bounds'].values()]:
        printed=f'{float(Fraction(value)):.6f}'
        assert printed in si and printed in main,printed
    # S4 compares to matching at full retention using its unrounded limit.
    # The rounds module independently reconstructs U and both truncated means.
    upper=Fraction(stat['U'])
    limits={Fraction(t):Fraction(x) for t,x in stat['tau_bounds'].items()}
    cap=min((t-lower)/(t-upper) for t,lower in limits.items() if t>upper)
    assert cap==Fraction(stat['threshold']) and 0<cap<1
    require(r'\frac{'+str(cap.numerator)+'}{'+str(cap.denominator)+'}',si)
    hundredths=math.floor(10000*(1-cap))
    discard=f'{hundredths//100}.{hundredths%100:02d}'
    for text in (main,si):
        require(discard+r'\%',text)
    print(f'At full-retention strip risk: retention <= {cap}, rejection >= {discard}%.',flush=True)
    for k in (25881,9771):
        assert any(r['k']==k and r['bits']==24 for r in stat["rows"])
    assert '9.771' in main and '9.771' in si
    width48(si)
    values=dict(re.findall(r'\\csname val@(\w+)\\endcsname\{(.*)\}',(A.parent/'tables/values.tex').read_text('utf8')))
    assert Fraction(values['bbLo'])-Fraction(values['bbHi'])>Fraction('1.26')
    for text in (main,si):
        require('more than 1.26 percentage points',text)
    for b in 'XZ':
        j=read('finite/record_risk')[b]
        m=read('finite/kunlun_model')[b]
        vals=[j['rules'][x]['q90']['risk_pct'] for x in ['D7','B7','B6','F12']]
        conf=j['resampling']['1000']['quota']['adjusted2']
        prefix=r'\('+b+r'\)'
        row=[prefix,f"{j['n']:,}"]+[f'{x:.3f}' for x in vals+[j['delta_quota']]]
        require('&'.join(row+[f"[{conf[0]:.3f}, {conf[1]:.3f}]"])+r'\\',si)
        shared=j['shared']['common_uniform']
        assert abs(vals[0]-vals[1]-j['delta_quota'])<1e-8
        assert abs(shared['risk_D_pct']-shared['risk_B_pct']-shared['diff_pp'])<1e-8
        vals=[f"{100*float(Fraction(m[x]['r'+q])):.6f}" for q in ['90','100'] for x in ['distance3','six','extra']]
        require(b+'&'+'&'.join(vals[:3])+'&&'+'&'.join(vals[3:])+r'\\',si)
        for u in m['uniform']:
            top=math.ceil(10**12*Fraction(u['penalty_upper']))
            low=math.floor(10**8*Fraction(u['guaranteed_risk_gap']))
            require(f"&0.{u['grid']}&0.{top:012d}&{low//1000000}.{low%1000000:06d}"+r'\\',si)
    print('Verified entropy classes, layout risks, optimal bounds and Kunlun tables.',flush=True)

if __name__=='__main__':
    check()
