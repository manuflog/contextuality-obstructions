# independent re-check (integers only for scaling; 16x16 matrices for facets). Reads verification data, writes nothing there.
import json, numpy as np, itertools, sys
from collections import Counter
from math import gcd
R=sys.argv[1]
def scal(ctx,d,sg):            # product of tau^{sg*sum ab} X^a Z^b ; ZX = omega XZ ; returns omega exponent
    m=len(ctx[0])//2; e=0; b=[0]*m
    for v in ctx:
        for i in range(m): e+=sg*v[2*i]*v[2*i+1]+2*b[i]*v[2*i]; b[i]+=v[2*i+1]
    assert e%2==0; return (e//2)%d
def comm(u,v,d): return sum(u[i+1]*v[i]-u[i]*v[i+1] for i in range(0,len(u),2))%d==0
def spec(v,d,sg):
    g=d
    for x in v: g=gcd(g,x)
    n=d//g; c=scal([v]*n,d,sg) if (n*sum(v[i]*v[i+1] for i in range(0,len(v),2)))%2==0 else None
    # W^n = tau^{sg n q} * omega^{q n(n-1)/2}, q=sum ab
    q=sum(v[i]*v[i+1] for i in range(0,len(v),2)); t=(sg*n*q+q*n*(n-1))%(2*d)
    return None if t%2 else frozenset(j for j in range(d) if (n*j-t//2)%d==0)
