# explicit integer examples, exact over Z: copy 1 = (Uv,0), copy 2 = (0,U'v) with rational orthogonal U,U' (Cayley), plus e_1,e_d
import itertools,json
from fractions import Fraction as Q
from math import lcm,gcd
import sympy as sp
from ds import col,bases,ck,c18
def cay(A): n=A.shape[0];return (sp.eye(n)-A).inv()*(sp.eye(n)+A)
def skew(n,L):
    A=sp.zeros(n);it=iter(L)
    for i in range(n):
        for j in range(i+1,n): x=next(it);A[i,j]=x;A[j,i]=-x
    return A
def prim(v):
    m=lcm(*[int(x.q) for x in v]);w=[int(x*m) for x in v];g=gcd(*w);return [x//g for x in w]
def run(K,d,L1,L2):
    n=d-1;U,V=cay(skew(n,L1)),cay(skew(n,L2))
    R=[prim(U*sp.Matrix(v))+[0] for v in K]+[[0]+prim(V*sp.Matrix(v)) for v in K]+[[1]+[0]*n,[0]*n+[1]]
    N=len(R);G=[[i!=j and sum(a*b for a,b in zip(R[i],R[j]))==0 for j in range(N)] for i in range(N)];B=bases(G,d)
    print(d,N,'edges',sum(map(sum,G))//2,'bases',len(B),'KS',not col(G,B,range(N)),'critical',all(col(G,B,set(range(N))-{r}) for r in range(N)),'max entry',max(abs(x) for r in R for x in r));return R
import random
C=ck()
for k in range(60):
  rr=random.Random(k);l1=[rr.randint(-6,6) for _ in range(3)];l2=[rr.randint(-6,6) for _ in range(3)];print(l1,l2);a=run(C,4,l1,l2)
  if sum(1 for i in range(64) for j in range(i) if sum(x*y for x,y in zip(a[i],a[j]))==0)==205: break
for k in range(60):
  rr=random.Random(k);l1=[rr.randint(-4,4) for _ in range(6)];l2=[rr.randint(-4,4) for _ in range(6)]
  b=run(c18(),5,l1,l2)
  if sum(1 for i in range(38) for j in range(i) if sum(x*y for x,y in zip(b[i],b[j]))==0)==163: print(l1,l2);break
json.dump({'d4_64':a,'d5_38':b},open('hinge_examples.json','w'))
