"""Independent path weights, truncations via Horner and rational residuals."""
from fractions import Fraction as F
from math import isqrt
import subprocess,os,sys
from pathlib import Path
import json
M=10**8
def up(y):
    a,b=divmod(y.numerator,y.denominator)
    return a+bool(b)
def bernoulli_upper(s):
    assert 0<s<1
    term=F(1)
    for i in range(11,0,-1):
        term=1-s*term/i
    # Odd partial sum of exp(-s), with the other endpoint by the next term.
    assert 0<term<1
    return (1-term)/2
def mixed(b):
    assert 0<b<1
    a=isqrt(up(M*M*b))
    if a*a<M*M*b:a+=1
    z=F(a,M)
    assert (z-F(1,M))**2<b<=z*z<1
    return z+b/z
def row(J,g,x,al,bt):
    # Write p_max/(1-2*p_max) directly, dropping the +2 only for g=6.
    ratio=x/(2*g*J+(2 if g==24 else 0)-2*x)
    def mix(k):
        return mixed(ratio*k/30)
    data=[113 if g==24 else 36,M,int(g==24)]
    for last in range(2 if g==24 else 1):
        for i,spat in enumerate((120,268,140)):
            caps=(spat,108,32,16)
            temp=[]
            for mult,power in zip(caps,(12,13,18,21)):
                f=bernoulli_upper(ratio*(J+1)*mult/15)
                c=bt**power
                temp.extend([((1-f)*c,f/c)]*2)
            for label in [0,1]:
                for (u,entry) in zip((1,-1,0,0,1,-1,1,-1),temp):
                    data.append(up(M*entry[label]*al**u))
            k1,k2,cnt=[(84,36,2),(162,106,3),(82,58,1)][i]
            if last:
                val=(mix(k1)+mix(32))/al
            else:
                # Maximize the weight over both orientations of each pair.
                val=sum(max(al*mix(u)+mix(v)/al,al*mix(v)+mix(u)/al)
                        for u,v in [(k1,k2),(32,16)])
            data.append(up(M*(val+cnt*mix(16))))
    return ' '.join(map(str,data)),mix(160*(J+1)),mix(320*(J+1))
def evaluate(program,graph,k,baseline):
    old=baseline['strip24' if k==5 else 'strip6']
    cases=([(10,24,'.078','1.79','.853'),(15,24,'.078','1.98','.853')] if k==5 else
           [(6250,6,'.078','1.005','.911'),(3750,6,'.07635','1.005','.9095')])
    params=[row(j,g,F(x),F(al),F(bt)) for j,g,x,al,bt in cases]
    lines=subprocess.check_output([program,graph,str(k)],input='\n'.join(z[0] for z in params),text=True).splitlines()
    stages=[list(map(int,s.split()[1:])) for s in lines if s.startswith("level")]
    assert stages[-1][1:3]==([21328,221420] if k==5 else [23098650,233519346])
    out=[]
    for opt,p,check,line in zip(cases,params,old,lines[-2:]):
        start,mn,ratio,margin=map(int,line.split()[1:]);assert margin>0
        j,g,x,alpha,beta=opt
        h=2*j;alpha=F(alpha)
        if k==5:
            assert start==check['v_start'] and margin==check['min_slack']
            dmax=g*(h+1)
            upper=F(start,M)*g*alpha**(1-h)*p[2]*((dmax-1)*p[1]+p[2])
            assert upper==F(check['bound']) and alpha>F(h+2,h+1)
        else:
            assert (start,mn,ratio)==(check['v0'],check['vmin'],check['ceil_ratio_1e8'])
            eta=F(check['eta']); assert F(ratio,M)<eta<1
            assert F(start,mn)*p[2]**2<check['C']
            assert (12*j+13)*(eta/alpha)**2<12*j+1
            upper=g*(12*j+1)*check['C']*(eta/alpha)**(h-1)/(1-eta)
            assert upper*10**check['power10']<1
        D=F(baseline['front'][int(g==6 or j==15)]['missed'])
        loss=1-D/(1-2*upper)**2
        assert loss>(F('.137') if j==10 else F('.43'))
        out.append(dict(J=j,g=g,d=1+2*g*j,margin=margin,v0=start,vmin=mn,ratio_up_e8=ratio,
                        upper_up_e20=up(upper*10**20),discard_floor_e9=int(loss*10**9)))
    return dict(stages=stages,all_candidates=sum(a[2]+a[3] for a in stages),bounds=out)
