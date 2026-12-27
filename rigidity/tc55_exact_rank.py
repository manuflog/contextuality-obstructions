# own exact check: coordinates in Q(zeta_12)... entries lie in Q(sqrt -3); mod p with conjugate pair
import re,itertools
from flint import nmod_mat,fmpz
from pysat.solvers import Cadical153
from itertools import combinations
import os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'tc55_flex.py')).read()
tab=src[src.index('R={'):src.index('keys=')]
p=(1<<61)-1
while not(fmpz(p).is_prime() and p%12==1):p-=2
s=next(x for x in (pow(a,(p-1)//3,p) for a in range(2,50)) if x!=1) # omega
class Z:
    def __init__(z,a,b):z.a,z.b=a%p,b%p
    def __add__(x,y):y=c(y);return Z(x.a+y.a,x.b+y.b)
    __radd__=__add__
    def __neg__(x):return Z(-x.a,-x.b)
    def __sub__(x,y):return x+(-c(y))
    def __rsub__(x,y):return c(y)+(-x)
    def __mul__(x,y):y=c(y);return Z(x.a*y.a,x.b*y.b)
    __rmul__=__mul__
    def __truediv__(x,y):i=pow(y,-1,p);return Z(x.a*i,x.b*i)
    def conjugate(x):return Z(x.b,x.a)
c=lambda y:y if isinstance(y,Z) else Z(y,y)
w=Z(s,s*s);w2=w*w;nu=-w2;nb=nu.conjugate();rt=w-w2;be=-2+rt;ga=(5+rt)/2
ns=dict(w=w,w2=w2,nu=nu,nb=nb,be=be,ga=ga);exec(tab,ns);R=ns['R'];V=[[c(x) for x in R[k]] for k in sorted(R)];n=len(V)
ip=lambda u,v:sum((a.conjugate()*b for a,b in zip(u,v)),Z(0,0)).a
E=[(i,j) for i,j in combinations(range(n),2) if ip(V[i],V[j])==0]
ad=[set() for _ in V]
for i,j in E:ad[i].add(j);ad[j].add(i)
T=[(i,j,k) for i,j in E for k in ad[i]&ad[j] if k>j]
def col(x=-1):
    with Cadical153(bootstrap_with=[[-i-1,-j-1] for i,j in E if x not in(i,j)]+[[a+1 for a in t] for t in T if x not in t]) as q:return q.solve()
rows=[]
for i,j in E:
    for a,b in((i,j),(j,i)):
        r=[0]*(6*n)
        for k in range(3):r[6*a+3+k]=V[b][k].a;r[6*b+k]=V[a][k].b
        rows.append(r)
rk=nmod_mat(len(rows),6*n,[x for r in rows for x in r],p).rank()
print('rays',n,'pairs',len(E),'triads',len(T),'uncol',not col(),'critical',all(col(i) for i in range(n)),'rank',rk,'flex',6*n-rk-2*n-8)
# connected non-orthogonality graph => trivial stabilizer
