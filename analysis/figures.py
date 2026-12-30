"""Regenerate the vector figures with ReportLab 4.4.9, from the archived counts."""
from collections import Counter
from fractions import Fraction as F
from math import log
from pathlib import Path
import json
import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'figures'
data = json.loads((HERE/'rounds/estimates/stats_independent.json').read_bytes())
for name,f in [('R','Vera'),('B','VeraBd')]:
    pdfmetrics.registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/(f+'.ttf'))))
ink, muted, grid = '#112A40','#425971','#BCCBD4'
# One color per readout in every figure: P blue, Q teal, M orange.
blue,teal,orange = '#204E95','#007564','#B94310'
pale = {'P':'#BAD2F3','Q':'#ACE1D5','middle':'#75C3B6','M':'#FBF1EA'}
W=510

def begin(name,h,title,w=510):
    global c,H,W
    H,W=h,w
    c=canvas.Canvas(str(OUT/(name+'.pdf')),pagesize=(W,H),invariant=True,pageCompression=1)
    c.setTitle(title)
def text(x,y,t,size=8,col=ink,b=False,align='l'):
    f='B' if b else 'R'
    width=pdfmetrics.stringWidth(t,f,size)
    x-=width*{'l':0,'c':.5,'r':1}[align]
    assert x>=-.3 and x+width<=W+.3 and y<H-1,(x,y,t)
    c.setFont(f,size);c.setFillColor(HexColor(col));c.drawString(x,H-y,t)
def line(x,y,X,Y,col=grid,lw=.55,dashed=False):
    c.saveState()
    c.setStrokeColor(HexColor(col));c.setLineWidth(lw)
    if dashed:c.setDash(3,2)
    c.line(x,H-y,X,H-Y);c.restoreState()
def path(points,col,lw=0):
    p=c.beginPath()
    p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:p.lineTo(x,H-y)
    if not lw:p.close()
    c.setFillColor(HexColor(col));c.setStrokeColor(HexColor(col));c.setLineWidth(lw or .5)
    c.drawPath(p,fill=not lw,stroke=bool(lw))
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def dot(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,fill=1,stroke=0)
def mark(x,y,kind,s=1):
    """Marker of a readout: square for P, circle for Q, diamond for M."""
    if kind=='P':box(x-2.6*s,y-2.6*s,5.2*s,5.2*s,blue)
    elif kind=='Q':dot(x,y,2.75*s,teal)
    else:path([(x,y-3.4*s),(x+3.4*s,y),(x,y+3.4*s),(x-3.4*s,y)],orange)
def arrow(x,y,X,Y,col,lw=1.3):
    """Horizontal or vertical arrow with its tip at (X,Y)."""
    dx,dy=(X>x)-(X<x),(Y>y)-(Y<y)
    assert abs(dx)+abs(dy)==1
    line(x,y,X-4*dx,Y-4*dy,col,lw)
    path([(X,Y),(X-4.8*dx+2.7*dy,Y-4.8*dy+2.7*dx),(X-4.8*dx-2.7*dy,Y-4.8*dy-2.7*dx)],col)
def lower(q):
    return max((F(a)-F(u)*(1-q))/q for u,a in data['tau_bounds'].items())

def fig1():
    """Three schedules on a distance-13 patch, drawn with three groups per layer."""
    d,g=13,3
    n,layers,strip=(d+1)//2,d-1,(d-1)//g
    cuts=[[k for k in range(n) if k*g//n==i] for i in range(g)]
    groups=[(v[0],v[-1]+1) for v in cuts]
    assert strip*g==layers==12 and [b-a for a,b in groups]==[3,2,2]
    begin('figure1',184,'Three schedules with the same number of bits')
    text(1,9,'(a)   One layer',9.1,ink,True)
    x0,s=6,15.5
    fired=(1,5)
    bits=[sum(a<=k<b for k in fired)%2 for a,b in groups]
    assert bits==[1,0,1] and len(fired)%2==0
    def detectors(y):
        for k in range(n):dot(x0+(k+.5)*s,y,3.5 if k in fired else 1.25,ink if k in fired else muted)
    mid=x0+n*s/2
    text(x0,35,'P   one parity per layer',7.8,blue,True)
    box(x0,41,n*s,17,pale['P']);detectors(49.5)
    text(mid,71,'0',10,blue,True,'c')
    text(mid,82,'two detections cancel',7.6,ink,False,'c')
    text(x0,112,'Q   one parity per group',7.8,teal,True)
    for i,(a,b) in enumerate(groups):
        box(x0+a*s+.8,118,(b-a)*s-1.6,17,pale['middle' if i==1 else 'Q'])
        text(x0+(a+b)/2*s,148,str(bits[i]),10,teal,True,'c')
    detectors(126.5)
    text(mid,159,'both detections show',7.6,ink,False,'c')
    line(134,1,134,180)

    def patch(x,y,kind,w=40,h=37.2):
        dy,dx=h/layers,w/n
        line(x,y-1.6,x+w,y-1.6,ink,1.2)
        for j in range(layers):
            seen=kind=='P' or j<strip
            if kind=='P':box(x+.3,y+j*dy,w-.6,dy-.75,pale['P'])
            elif seen:
                for i,(a,b) in enumerate(groups):
                    box(x+a*dx+.3,y+j*dy,(b-a)*dx-.6,dy-.75,pale['middle' if i==1 else 'Q'])
            for k in range(n):
                dot(x+(k+.5)*dx,y+(j+.5)*dy-.35,.5,(blue if kind=='P' else teal) if seen else '#A9B7C0')
    text(144,9,'(b)   12 bits per reading',9.1,ink,True)
    text(280,9,'d = 13, g = 3',8,muted)
    text(482,8,'Error limit',7.9,ink,True,'c')
    cols=[214,259,322,367]
    for x,t in zip(cols,['1','2','T−1','T (last)']):
        text(x+20,25,t,7.6,ink if x==367 else muted,x==367,'c')
    text(206,25,'Reading',7.6,muted,False,'r')
    text(433,25,'Distance',7.6,muted,False,'c')
    text(482,16.5,'as d grows',7.6,muted,False,'c')
    text(482,25,'g ≥ 24',7.6,ink,True,'c')
    for i,(name,sub,col,kinds) in enumerate([('P','repeated',blue,'PPPP'),('Q','repeated',teal,'QQQQ'),('M','Q, then P last',orange,'QQQP')]):
        y=33+51*i
        if i==2:box(140,y-7,370,50.5,pale['M'])
        text(146,y+17,name,12,col,True);text(146,y+28,sub,7.6,col)
        for x,k in zip(cols,kinds):patch(x,y,k)
        for z in (-4,0,4):dot(310.5+z,y+18.6,.8,muted)
        full=kinds[-1]=='P'
        text(433,y+23.5,str(d if full else strip+1),12.5,blue if full else teal,True,'c')
        good=kinds[0]=='Q'
        shade=teal if good else '#9C1C1C'
        arrow(462,y+19,477,y+19,shade)
        text(481,y+23.5,'0' if good else '1/2',12.5,shade,True)
    line(455,1,455,180,grid,.6)
    c.save()

def fig2():
    """Simultaneous bounds. Each point is a separate, fixed-size comparison."""
    tab=json.loads((HERE/'six/panel.json').read_bytes())['bounds']
    switch=json.loads((HERE/'six/switch.json').read_bytes())['bounds']
    sizes=list(range(13,122,12))
    assert [r['d'] for r in tab]==[r['d'] for r in switch]==sizes
    assert [r['d'] for r in tab if r['P_min']>r['Q_max']]==sizes[2:]
    kept=[r for r in switch if r['discard_min']>0]
    assert [r['d'] for r in switch if r['gap_min']>0]==[r['d'] for r in kept]==sizes[3:]
    begin('figure2',176,'Error and required attempts for ten patch sizes')
    text(1,9,'(a)   Bounds on optimal logical error (%)',9.1,ink,True)
    X=lambda i:30+24*i
    Y=lambda v:146-120*v/500000
    for k in range(6):
        line(21,Y(1e5*k),X(9)+9,Y(1e5*k),grid if k else muted,.48)
        text(17,Y(1e5*k)+2.5,str(10*k),7.4,muted,False,'r')
    for i,d in enumerate(sizes):text(X(i),157.5,str(d),7.6,ink,False,'c')
    text(X(4.5),171,'Patch distance d',8,ink,False,'c')
    up=lambda v:'at most %.2f'%(((v+99)//100)/100)
    for kind,vals,col,name,end,dy in [
        ('P',[r['P_min'] for r in tab],blue,'P repeated','at least %.2f'%((tab[-1]['P_min']//100)/100),-1),
        ('M',[r['M_max'] for r in switch],orange,'M   Q, then P last',up(switch[-1]['M_max']),-14),
        ('Q',[r['Q_max'] for r in tab],teal,'Q repeated',up(tab[-1]['Q_max']),4.5)]:
        for i in range(9):line(X(i),Y(vals[i]),X(i+1),Y(vals[i+1]),col,.7,True)
        for i,v in enumerate(vals):mark(X(i),Y(v),kind)
        y=Y(vals[-1])+dy
        text(X(9)+13,y,name,7.6,col,True);text(X(9)+13,y+8.8,end,7.4,col)
    line(343,1,343,172)
    text(351,9,'(b)   Attempts per kept shot',9.1,ink,True)
    text(351,21,'Lower bound for P to match M',7.6,muted)
    X=lambda i:379+18.4*i
    Y=lambda v:146-56*log(float(v))/log(10)
    for v in (1,3,10,30,100):
        line(371,Y(v),X(6)+12,Y(v),grid if v>1 else muted,.48)
        text(367,Y(v)+2.5,str(v),7.4,muted,False,'r')
    pts=[(X(i),Y(F(10**6,10**6-r['discard_min']))) for i,r in enumerate(kept)]
    for a,b in zip(pts,pts[1:]):line(*a,*b,orange,.7,True)
    for r,(x,y) in zip(kept,pts):
        mark(x,y,'M');text(x,157.5,str(r['d']),7.6,ink,False,'c')
    text(pts[-1][0]-7,pts[-1][1]-3,'at least %d'%(10**6//(10**6-kept[-1]['discard_min'])),7.6,orange,True,'r')
    text(X(3),171,'Patch distance d',8,ink,False,'c')
    c.save()

def fig3():
    """Order of the optimal errors at five noise rates, and two families of hardware maps."""
    limits=json.loads((HERE/'crossover/results.json').read_bytes())
    samples=sorted(limits['cases'],key=lambda r:r['p'])
    assert [(r['p'],r['upper']) for r in samples]==[(80,'P'),(85,'P'),(165,'Q'),(170,'Q')]
    # Each marker is the readout compared with P. The third entry says whether P errs less.
    pts=[(r['p'],'Q',r['upper']=='P',F(r['U'])/F(r['L'])) for r in samples]
    pts+=[(200,'Q',False,F(data['U'])/lower(F(1))),(200,'M',False,F('0.128248')/lower(F(1)))]
    begin('figure3',168,'Fixed width, full retention')
    text(1,9,'(a)   Which readout errs less at d = 25',9.1,ink,True)
    x0,x1=31,238
    X=lambda p:x0+(p-70)*(x1-x0)/143
    Y=lambda r:83-50*log(float(r))/log(2)
    top,base=28,138
    box(x0,top,x1-x0,Y(1)-top,'#E3F4F0');box(x0,Y(1),x1-x0,base-Y(1),'#E6EEFA')
    for r in (.5,1,2):
        line(x0,Y(r),x1,Y(r),ink if r==1 else grid,.9 if r==1 else .45)
        text(x0-4,Y(r)+2.6,'%g'%r,7.5,muted,False,'r')
    text(x0,22.5,'Error of P divided by error of the other readout',7.6,muted)
    text(x0+6,46,'P errs more',8.2,teal,True);text(x1-6,127,'P errs less',8.2,blue,True,'r')
    # The two inner rates bracket at least one P/Q crossing.
    y=Y(1)+7
    line(X(85),y,X(165),y,ink,.85)
    for p in (85,165):line(X(p),y-3,X(p),y,ink,.85)
    text((X(85)+X(165))/2,y+10,'P/Q crosses 1 in this range',7.6,ink,False,'c')
    for p,other,less,ratio in pts:
        assert 0<ratio<1
        x,y,col=X(p),Y(ratio if less else 1/ratio),orange if other=='M' else teal
        arrow(x,y,x,y+(13 if less else -13),col);mark(x,y,other)
        if p in (85,200):text(x+(7 if less else -7),y+2.6,other,8,col,True,'l' if less else 'r')
    line(x0,base,x1,base,muted)
    for p in (80,120,160,200):
        line(X(p),base,X(p),base+2.5,muted)
        text(X(p),base+11,'%.2f'%(p/1000),7.5,muted,False,'c')
    text((x0+x1)/2,163,'Circuit noise p (%)',8,ink,False,'c')
    line(252,1,252,165)

    # Whiskers are extrema of the whole family, including every tie.
    # Quantiles use the order statistic with rank ceil(n*q).
    counts=json.loads((HERE/'finite/counts.json').read_bytes())
    text(262,9,'(b)   Seven-bit maps on Kunlun',9.1,ink,True)
    X=lambda pct:290+(pct-27)*(214/14)
    for v in (28,31,34,37,40):
        line(X(v),20,X(v),138,grid,.45)
        text(X(v),149,str(v),7.5,muted,False,'c')
    line(290,138,504,138,muted)
    def label(x,y,t,col,b=True,align='l'):
        width=pdfmetrics.stringWidth(t,'B' if b else 'R',7.6)
        box(x-(width if align=='r' else 0)-1.5,y-7.2,width+3,9.4,'#FFFFFF');text(x,y,t,7.6,col,b,align)
    for j,b in enumerate('XZ'):
        v=counts[b]
        top=22+60*j
        text(264,top+29,b,11,ink,True)
        ends=[]
        for i,(key,clr,name) in enumerate([('extensions',teal,'63 maps of distance two'+' or three'*j),('distance_three',blue,'%s maps of distance three')]):
            a=sorted(Counter(dict(v[key])).elements())
            n=len(a)
            assert n==((63,4268),(63,19001))[j][i]
            l,t,m,u,r=[X(100*z/v['shots']) for z in (a[0],a[(n-1)//4],a[(n-1)//2],a[(3*n-1)//4],a[-1])]
            assert 290<=l<=t<m<u<=r<=504
            y=top+13+26*i
            ends.append(l if i else r)
            line(l,y,r,y,clr,1.05)
            for z in (l,r):line(z,y-3,z,y+3,clr,1)
            box(t,y-4,u-t,8,clr);line(m,y-4,m,y+4,'#FFFFFF',.95)
            if i:label(r,y+13.5,name%f'{n:,}',clr,align='r')
            else:label(r+7,y+2.7,name,clr)
        # Every extension beats every distance-three map in X. The families overlap in Z.
        assert (ends[1]>ends[0])==(j==0)
        if j==0:
            y=top+26
            line(ends[0],y,ends[1],y,ink,.8)
            for z in ends:line(z,y-3,z,y+3,ink,.8)
            label(ends[1]+6,y+2.7,'%.2f percentage points'%((ends[1]-ends[0])*14/214),ink,False)
    line(262,80,504,80)
    text(397,163,'Observed word error at full retention (%)',8,ink,False,'c')
    c.save()

def retention():
    """Supplementary curve: the distance-25 bounds as shots are discarded."""
    begin('retention',150,'Bounds on optimal error against retention',330)
    x0,x1,top,base=26,318,20,120
    X=lambda q:x0+(q-82)/18*(x1-x0)
    Y=lambda z:base-(z-9.3)*(base-top)/7.3
    pts=[(X(i/10),Y(100*float(lower(F(i,1000))))) for i in range(820,1001)]
    flat=Y(100*float(F(data['U'])))
    path(pts+[(x1,flat),(x0,flat)],'#DEF3ED')
    for v in (10,12,14,16):
        line(x0,Y(v),x1,Y(v));text(x0-5,Y(v)+2.6,str(v),7.5,muted,False,'r')
    line(x0,base,x1,base,muted)
    for v in range(82,101,3):
        line(X(v),base,X(v),base+2.5,muted);text(X(v),base+11,str(v),7.5,muted,False,'c')
    path(pts,blue,1.65);line(x0,flat,x1,flat,teal,1.7)
    text(0,9,'Optimal logical error (%)',8,muted)
    text(X(90),Y(13.1),'P repeated, lower bound',8,blue,True,'r')
    text(X(99.7),flat-5,'Q repeated, upper bound',8,teal,True,'r')
    text((x0+x1)/2,146,'Shots kept (%)',8,ink,False,'c')
    c.save()

if __name__=='__main__':
    fig1()
    fig2()
    fig3()
    retention()
