"""Schematic of the dual interface and terminal connections."""
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from pathlib import Path
from reportlab import __file__ as rl
for key,name in [('R','Vera'),('B','VeraBd')]:
    pdfmetrics.registerFont(TTFont(key,str(Path(rl).parent/'fonts'/(name+'.ttf'))))
c=canvas.Canvas(str(Path(__file__).resolve().parents[1]/'figures'/'crossings.pdf'),pagesize=(490,122),invariant=1,initialFontName='R',initialFontSize=8)
blue='#213955';teal='#006D67';orange='#AD4119';gray='#C2D1DA';ink='#3B546F'
def line(a,b,col=gray,w=.85):
    c.setLineWidth(w);c.setStrokeColor(HexColor(col));c.line(*a,*b)
def point(a,col,s=2.4):
    c.setFillColor(HexColor(col));c.circle(*a,s,stroke=0,fill=1)
def caption(x,y,s,bold=False):
    c.setFillColor(HexColor(blue if bold else ink));c.setFont('B' if bold else 'R',9 if bold else 8)
    c.drawCentredString(x,y,s)
def average(a,b):return ((a[0]+b[0])/2,(a[1]+b[1])/2)
def grid(x):return {(i,j):(x+i*31,23+j*19) for i in range(6) for j in range(5)}
def network(nodes):
    for i,j in nodes:
        for t in ((i+1,j),(i,j+1),(i-1,j+1)):
            if t in nodes:line(nodes[i,j],nodes[t])
caption(116,111,'A    No interior crossing',True)
caption(373,111,'B    Disjoint crossings',True)
a=grid(38)
network(a)
def reached(v):return v[0]<[3,2,3,3,2][v[1]]
for i in range(5):
    for j in range(4):
        u=(i,j);v=(i+1,j);w=(i,j+1);z=(i+1,j+1)
        for tri in [(u,v,w),(z,v,w)]:
            middle=tuple(sum(a[k][r] for k in tri)/3 for r in (0,1))
            for m,n in zip(tri,tri[1:]+tri[:1]):
                if reached(m)!=reached(n):line(middle,average(a[m],a[n]),orange,2.25)
for v,p in a.items():point(p,teal if reached(v) else blue)
caption(116,5,'The dual interface spans the time direction.')
b=grid(295)
network(b)
s=(261,61);t=(484,61)
for j in range(5):
    line(s,b[0,j]);line(b[5,j],t)
for j in [0,2,4]:
    for i in range(5):line(b[i,j],b[i+1,j],teal,2.3)
    line(s,b[0,j],orange,1.6);line(b[5,j],t,orange,1.6)
for v,p in b.items():point(p,blue)
for node,title in [(s,'L'),(t,'R')]:
    point(node,blue,3.2);caption(node[0],node[1]+10,title,True)
caption(372,5,'Each path has its own two access edges.')
line((239,3),(239,120))
c.save()
