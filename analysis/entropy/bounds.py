"""Deterministic rational enclosures for Shannon entropy and fixed-size success.
No floating point operation in this module. Rates belong to [0,1/2].
"""
from fractions import Fraction as F
from math import prod
from functools import lru_cache
from collections import Counter

UNIT = 10**15

def floor(x):
    return x.numerator // x.denominator

def ceil(x):
    return -floor(-x)

def fixed(k,digits=15):
    a,b=divmod(k,10**digits)
    return str(a)+'.'+str(b).zfill(digits)

def interval(pair):
    return [fixed(pair[0]),fixed(pair[1])]

def root_scaled(n,d,power):
    """Integer floor of UNIT times the nonnegative power-th root of n/d."""
    assert 0<=n<=d
    low,high=0,UNIT+1
    target=n*UNIT**power
    while high-low>1:
        mid=(low+high)//2
        if d*mid**power<=target: low=mid
        else: high=mid
    assert d*low**power<=target<d*high**power
    return low

def physical_rate(row):
    """row holds ((alphabet size, alternatives first seen here), repetitions)."""
    bias=prod(F(500*(q-1)-q,500*(q-1)-q+2*m)**n for (q,m),n in row)
    return (F(1)-bias)/2

def rate_interval(x):
    assert 0<=x<=F(1,2)
    return floor(x*UNIT),ceil(x*UNIT)

def latent_rate_interval(abc):
    a,b,c=abc
    num=249**(8*a)*374**(4*b)*1871**c
    den=250**(8*a)*375**(4*b)*1875**c
    k=root_scaled(num,den,8)
    low=max(0,(UNIT-k-1)//2)
    high=(UNIT-k+1)//2
    assert (UNIT-2*high)**8*den<=num*UNIT**8<=(UNIT-2*low)**8*den
    return low,high

# log(2) and log(x) using 2 atanh((x-1)/(x+1)). On [1,2] this
# uses a ratio <= 1/3. Bound the remainder by a geometric series.
BITS=80
B=1<<BITS
def ln_range(y,terms=23):
    assert B<=y<=2*B
    v=F(y-B,y+B)
    s=sum(2*v**j/j for j in range(1,2*terms,2))
    return s,s+2*v**(2*terms+1)/((2*terms+1)*(1-v*v))

LN2=ln_range(2*B)
@lru_cache(maxsize=16384)
def surprisal(n,d):
    assert 0<n<=d
    e=d.bit_length()-n.bit_length()
    if (n<<e)>d: e-=1
    assert n<<e<=d<n<<(e+1)
    y,rem=divmod(d*B,n<<e)
    a,b=ln_range(y)
    if rem: b=ln_range(y+1)[1]
    return floor((e+a/LN2[1])*UNIT),ceil((e+b/LN2[0])*UNIT)

@lru_cache(None)
def h_at(k):
    assert 0<=k<=UNIT//2
    if k==0: return 0,0
    lo,hi=surprisal(k,UNIT)
    l2,h2=surprisal(UNIT-k,UNIT)
    return (k*lo+(UNIT-k)*l2)//UNIT,(k*hi+(UNIT-k)*h2+UNIT-1)//UNIT

def binary_entropy(rate_pair):
    low,high=rate_pair
    assert 0<=low<=high<=UNIT//2
    return h_at(low)[0],h_at(high)[1]

def entropy(counts):
    """Interval for joint entropy of integer masses with common denominator."""
    d=sum(counts)
    a=b=0
    for n,mult in Counter(counts).items():
        if not n: continue
        lo,hi=surprisal(n,d)
        a+=n*mult*lo
        b+=n*mult*hi
    return a//d,(b+d-1)//d

def weighted_sum(hist,func):
    a=b=0
    for key,count in hist.items():
        l,h=func(key)
        a+=count*l
        b+=count*h
    return a,b

def power_sum_ceiling(k):
    # k/UNIT <= actual first-hit probability <= 1/2.
    # The order 7/6 power sum decreases throughout this interval.
    u=k*(root_scaled(k,UNIT,6)+1)
    v=(UNIT-k)*(root_scaled(UNIT-k,UNIT,6)+1)
    return (u+v+UNIT-1)//UNIT

def success(nbits,hist):
    """Holder success bound rounded up. Compare exact integers before taking roots."""
    numerator = prod(power_sum_ceiling(k)**n for k,n in hist.items())
    denominator = UNIT**sum(hist.values())
    a=(numerator**6)<<nbits
    b=denominator**6
    assert 0<a<b
    high=root_scaled(a,b,7)+1
    assert (high-1)**7*b<=a*UNIT**7<=high**7*b
    return high
