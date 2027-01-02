"""Regenerate the vector figures with ReportLab 4.4.9, from the archived counts."""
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
    text(482,8,'(c) Large d',7.8,ink,True,'c')
    cols=[214,259,322,367]
    for x,t in zip(cols,['1','2','T−1','T (last)']):
        text(x+20,25,t,7.6,ink if x==367 else muted,x==367,'c')
    text(206,25,'Reading',7.6,muted,False,'r')
    text(433,25,'Distance',7.6,muted,False,'c')
    text(482,16.5,'g ≥ 11',7.6,muted,False,'c')
    text(482,25,'Error limit',7.7,ink,True,'c')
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

def fig3():
    """Simultaneous bounds. Each point is a separate, fixed-size comparison."""
    tab=json.loads((HERE/'six/panel.json').read_bytes())['bounds']
    switch=json.loads((HERE/'six/switch.json').read_bytes())['bounds']
    sizes=list(range(13,122,12))
    assert [r['d'] for r in tab]==[r['d'] for r in switch]==sizes
    assert [r['d'] for r in tab if r['P_min']>r['Q_max']]==sizes[2:]
    kept=[r for r in switch if r['discard_min']>0]
    assert [r['d'] for r in switch if r['gap_min']>0]==[r['d'] for r in kept]==sizes[3:]
    begin('figure3',176,'Error and required attempts for ten patch sizes')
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

def tolerance():
    """Figure 2. The two panels show different quantities at 10% word error."""
    rows=json.loads((HERE/'six/tolerance.json').read_bytes())['results']
    begin('figure2',186,'Tolerable noise and its gain at ten percent logical error')
    t,b=24,132
    def axes(x0,x1,y0,y1,yt,ticks):
        def xx(d):return x0+(x1-x0)*log(d/25)/log(241/25)
        def yy(v):return b-(b-t)*(v-y0)/(y1-y0)
        for v in yt:
            y=yy(v)
            emph=(v==1 and y1>1)
            line(x0-3,y,x1+3,y,muted if emph else '#DAE2E8',.68 if emph else .50,emph)
            text(x0-7,y+2.65,('%.2f'%v if y1<1 else ('%.1f'%v)+'×'),7.1,muted,False,'r')
        line(x0-3,b,x1+3,b,muted,.6)
        for v in ticks:
            x=xx(v)
            line(x,b,x,b+2.5,muted)
            text(x,b+12,str(v),7.4,muted,False,'c')
        text((x0+x1)/2,b+25,'Distance d (log scale)',8,ink,False,'c')
        return xx,yy
    def series(xx,yy,field,col,kind):
        pts=[]
        for r in rows:
            m,l,h=r[field]
            x=xx(r['d'])
            y=yy(m)
            pts.append((x,y))
            line(x,yy(l),x,yy(h),col,.82)
            for v in [l,h]:line(x-2.4,yy(v),x+2.4,yy(v),col,.82)
        path(pts,col,1.20)
        for x,y in pts:
            if kind:mark(x,y,kind,.86)
            else:dot(x,y,2.25,ink)
    def triangle(x,y):
        path([(x,y-3.3),(x-3.2,y+2.3),(x+3.2,y+2.3)],teal)
    ticks=[25,49,73,121,169,241]
    text(1,9,'(a)   Scaled noise at 10% error',9.2,ink,True)
    text(259,9,'(b)   Tolerance ratio, M / P',9.2,ink,True)
    line(250,3,250,162,'#CBD6DF',.6)
    X,Y=axes(31,213,.026,.134,[.04,.06,.08,.10,.12],ticks)
    series(X,Y,'p',blue,'P')
    series(X,Y,'m',orange,'M')
    for kind,lab,col in [('m','M',orange),('p','P',blue)]:
        text(221,Y(rows[-1][kind][0])+3.1,lab,9.3,col,True)
    text(36,32,'(d + 1) p',8.5,muted)
    X,Y=axes(288,475,.40,3.1,[.5,1,1.5,2,2.5,3],ticks)
    series(X,Y,'gain',ink,None)
    for r in rows:
        x,y=X(r['d']),Y(float(F(r['gain_opt_min'])))
        triangle(x,y)
    for v,col in [(rows[-1]['gain'][0],ink),(float(F(rows[-1]['gain_opt_min'])),teal)]:
        text(480,Y(v)+2.8,('%.2f×'%v),8.2,col,True)
    text(1,181,'Matching',7.8,muted,True)
    mark(53,178,'P',.78);text(60,181,'Whole layers',7.6,blue)
    mark(123,178,'M',.78);text(130,181,'Switch',7.6,orange)
    dot(170,178,2.2,ink);text(177,181,'Gain (95% intervals)',7.6,ink)
    triangle(286,178);text(295,181,'Lower bound on optimal gain (99.9%)',7.6,teal)
    c.save()


if __name__=='__main__':
    fig1()
    tolerance()
    fig3()
