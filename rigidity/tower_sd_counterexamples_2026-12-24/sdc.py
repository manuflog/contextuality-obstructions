import json,itertools,sys
from collections import defaultdict,Counter
from fractions import Fraction
from flint import *
from pysat.solvers import Cadical153
import os; D=os.path.dirname(os.path.abspath(__file__))+'/'
pe={'0':(0,0),'1':(1,0),'-1':(-1,0),'X':(1,1),'-X':(-1,1)}
def run(f):
    R=[tuple(pe[c] for c in r) for r in json.load(open(D+f))['rays']];n=len(R);d=4
    def ip(u,v):
        q=defaultdict(int)
        for (a,e),(b,g) in zip(u,v):
            if a*b:q[g-e]+=a*b
        return {k:c for k,c in q.items() if c}
    E={(i,j) for i in range(n) for j in range(i+1,n) if not ip(R[i],R[j])}
    ad=[{j for j in range(n) if (min(i,j),max(i,j)) in E} for i in range(n)]
    B=[(a,b,c,e) for a,b in E for c in ad[a]&ad[b] if c>b for e in ad[a]&ad[b]&ad[c] if e>c]
    def col(x=-1):
        with Cadical153(bootstrap_with=[[-i-1,-j-1] for i,j in E if x not in(i,j)]+[[i+1 for i in b] for b in B if x not in b]) as s:return s.solve()
    S=[[defaultdict(Fraction) for _ in range(d)] for _ in range(d)]
    for b in B:
        for i in b:
            v=R[i];N=sum(a*a for a,_ in v)
            for r in range(d):
                for c in range(d):
                    if v[r][0]*v[c][0]*v[c][1]:S[r][c][v[c][1]-v[r][1]]+=Fraction(v[r][0]*v[c][0]*v[c][1],N*len(B))
    const=all(not x or k==0 for r in S for q in r for k,x in q.items())
    M=[[S[r][c][0] for c in range(d)] for r in range(d)];L=1
    from math import lcm
    for r in M:
        for x in r:L=lcm(L,x.denominator)
    Mi=[[int(x*L) for x in r] for r in M];f=fmpz_mat(Mi).charpoly()
    fac=f.factor()[1];D_=f.discriminant()
    ph=sum(1 for v in R if len({e for a,e in v if a})>1);ph2=sum(1 for v in R if sum(e for a,e in v)>1)
    sys_=Counter()
    if D_!=0:
        for p in range(2,3000):
            if fmpz(p).is_prime() and D_%p:sys_[tuple(sorted(g.degree() for g,_ in nmod_poly([int(c) for c in f.coeffs()],p).factor()[1]))]+=1
    print(f,n,len(E),len(B),'uncol',not col(),'crit',all(col(i) for i in range(n)),'const',const,'L',L,Mi,'multi-X rays',ph2);print('  ',f,'factors',[str(g) for g,_ in fac],'cycle types',dict(sys_))
    # exact flex mod p at X=(3+4i)/5 ; variables (dv, dvbar)
    p=(1<<61)-1
    while not(fmpz(p).is_prime() and p%4==1):p-=2
    I=next(pow(a,(p-1)//4,p) for a in range(2,50) if pow(a,(p-1)//2,p)==p-1);X=(3+4*I)*pow(5,-1,p)%p;Y=pow(X,-1,p)
    V=[[a*(X if e else 1)%p for a,e in v] for v in R];W=[[a*(Y if e else 1)%p for a,e in v] for v in R]
    rows=[]
    for i,j in E:
        for (i1,j1) in ((i,j),(j,i)): # conj(v_i1).v_j1
            r=[0]*(8*n)
            for k in range(4):r[8*i1+4+k]=V[j1][k];r[8*j1+k]=W[i1][k]
            rows.append(r)
    rk=nmod_mat(len(rows),8*n,[x for r in rows for x in r],p).rank()
    G=sum(not sum(a*b for a,b in zip(W[i],V[j]))%p for i in range(n) for j in range(i+1,n))
    # trivial: complex scale each (2n) + u(4) 16 - 1
    print('   pairs at point',G,'flex',8*n-rk-2*n-15)
for f in ('sd_counterexample_core15.json','sd_counterexample_core19.json'):run(f)
