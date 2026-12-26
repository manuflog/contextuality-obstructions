# exact/hi-precision checks of the 6-context square at every even d
import itertools, math, sys
from collections import Counter
def lab(d):
    h=d//2; n=lambda v:tuple(x%d for x in v)
    X1h,X2h=(h,0,0,0),(0,0,h,0); Z1,Z2=(0,1,0,0),(0,0,0,1)
    add=lambda u,v:tuple(a+b for a,b in zip(u,v)); neg=lambda u:n(tuple(-a for a in u))
    r1=[X1h,X2h,neg(add(X1h,X2h))]; r2=[Z2,Z1,neg(add(Z1,Z2))]
    r3=[neg(add(X1h,Z2)),neg(add(X2h,Z1)),n(add(add(X1h,X2h),add(Z1,Z2)))]
    return [r1,r2,r3]
def sym(u,v): return u[0]*v[1]-u[1]*v[0]+u[2]*v[3]-u[3]*v[2]
def phase(C,d):
    # product of symmetric lifts W(v)=tau^{ab}X^aZ^b, ZX=w XZ; exponent of tau (order 2d)
    e=0; A=[0,0,0,0]
    for v in C:
        e+= v[0]*v[1]+v[2]*v[3]
        e+= 2*(A[1]*v[0]+A[3]*v[2])   # Z^b X^a = w^{ab} X^a Z^b
        A=[x+y for x,y in zip(A,v)]
    assert all(x%d==0 for x in A)     # X^d=Z^d=1
    return e%(2*d)
bad=0
for d in range(2,2050,2):
    M=lab(d); ctx=M+[list(c) for c in zip(*M)]; lam=[1]*3+[-1]*3
    ok=all(sym(u,v)%d==0 for C in ctx for u in C for v in C)
    s=[phase(C,d) for C in ctx]; ok&=all(x%2==0 for x in s)
    val=sum(l*x//2 for l,x in zip(lam,s))%d
    ok&=(val==d//2) and len({v for r in M for v in r})==9
    bad+=not ok
print("square certificate, all even d<=2048, failures:",bad)
def formula(d):
    q,r=divmod(d//2,6); return r*math.cos(2*math.pi*(q+1)/d)+(6-r)*math.cos(2*math.pi*q/d)
def dp(d,free=6,start=0):
    c=[1-math.cos(2*math.pi*k/d) for k in range(d)]
    best=[1e9]*d; best[0]=0
    for _ in range(free): best=[min(best[(j-k)%d]+c[k] for k in range(d)) for j in range(d)]
    return best
print("DP vs closed form max err:",max(abs(6-dp(d)[d//2]-formula(d)) for d in range(2,130,2)))
print("naive exhaustion:")
for d in (2,4,6):
    best=-9
    # gauge: row/col sums only depend on r,c with sum r = sum c ; also direct 9-cell run for d=2,4
    if d<=4:
        for g in itertools.product(range(d),repeat=9):
            R=[g[0]+g[1]+g[2],g[3]+g[4]+g[5],g[6]+g[7]+g[8]];K=[g[i]+g[i+3]+g[i+6] for i in range(3)]
            K[2]+=d//2
            S=sum(math.cos(2*math.pi*x/d) for x in R+K); best=max(best,S)
    else:
        for t in itertools.product(range(d),repeat=5):
            r=t[:3];k=list(t[3:]);k.append((sum(r)-sum(k)+d//2)%d)
            best=max(best,sum(math.cos(2*math.pi*x/d) for x in list(r)+k))
    print(d,best,formula(d))
for d in (2,4,6,8,10,12,16,20,24,32,48,64,128,192,1024): print(d,round(formula(d),6),"eps*",round(1-formula(d)/6,5))
print("limit",3*math.sqrt(3),1-math.sqrt(3)/2)
