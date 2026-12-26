# One qudit, every even d: explicit classical assignment for ALL Weyl operators, checked on every commuting pair (exact, Q/Z).
# f(v) is a number mod 1; f=exp(2 pi i f). Required: f(u)+f(v) = f(u+v) + (u^v)/(2d) whenever d | u^v, and f(v+d t) consistent.
import sys,itertools
from math import gcd
from fractions import Fraction as F
from functools import lru_cache
def ext(a,b):  # x,y with ax+by=1
    if b==0: return (a,0) if a in(1,-1) else None
    x0,y0,x1,y1,r,s=1,0,0,1,a,b
    while s: q=r//s; r,s=s,r-q*s; x0,x1=x1,x0-q*x1; y0,y1=y1,y0-q*y1
    return (x0*r,y0*r)
def build(k):
    @lru_cache(None)
    def cls(p,e): # canonical primitive representative of the class of primitive p in P^1(Z/2^e)
        n=2**e; a,b=p[0]%n,p[1]%n
        if a%2: c=b*pow(a,-1,n)%n; return (1,c),(0,1)
        c=a*pow(b,-1,n)%n; return (c,1),(-1,0)      # p ^ q = 1
    def odd2(v): # 2-adic content i, v=2^i w, w not both even
        i=0; a,b=v
        while a%2==0 and b%2==0:
            a//=2;b//=2;i+=1
            if i>k: break
        return i,(a,b)
    @lru_cache(None)
    def f(v):
        if v==(0,0): return F(0)
        i,w=odd2(v)
        if 2*i>k: return F(0)
        if 2*i==k: return F(1,2)
        e=k-2*i; p,q=cls((w[0]%2**e,w[1]%2**e),e)
        # w = x p + y 2^e q, with p^q = 1 : x = w^q , y 2^e = p^w
        x=w[0]*q[1]-w[1]*q[0]; y=p[0]*w[1]-p[1]*w[0]; assert y%2**e==0 and x%2; y//=2**e
        r=f((2**(i+1)*p[0],2**(i+1)*p[1]))/2
        return (F(x*y,2)+x*r)%1
    return f
def check(d):
    k=0
    while d%2**(k+1)==0: k+=1
    f=build(k); V=list(itertools.product(range(d),repeat=2)); n=0
    for u in V:
        assert (f(u)*d).denominator==1             # a d-th root of unity
        for t in ((d,0),(0,d)):                      # W+(v+dt) = (-1)^(v^t/d) W+(v)
            s=(u[0]*t[1]-u[1]*t[0])//d
            assert (f((u[0]+t[0],u[1]+t[1]))-f(u)-F(s,2)).denominator==1
    for u in V:
        for v in V:
            w=u[0]*v[1]-u[1]*v[0]
            if w%d==0:
                n+=1; assert (f(u)+f(v)-f((u[0]+v[0],u[1]+v[1]))-F(w//d,2)).denominator==1,(d,u,v)
    return n
for d in map(int,sys.argv[1:]): print('d',d,'commuting ordered pairs checked',check(d),flush=True)
