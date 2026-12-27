import itertools, random, numpy as np
from flint import nmod_mat
from pysat.solvers import Cadical153
from h import rays
p=2**61-1
random.seed(7)
inv=lambda x:pow(x,-1,p)
class F:  # element of F_p
    __slots__='v'
    def __init__(s,v): s.v=v%p
    def __mul__(s,o): return F(s.v*(o.v if isinstance(o,F) else o))
    __rmul__=__mul__
    def __truediv__(s,o): return F(s.v*inv(o.v if isinstance(o,F) else o))
def peres():
    a,b,c=[random.randrange(2,p) for _ in range(3)]
    R=rays(F(a),F(b),F(c));C=rays(F(2*inv(a)),F(2*inv(b)),F(2*inv(c)))  # formal conjugates, |a|^2=2; generic phase
    g=lambda t:[x.v if isinstance(x,F) else x%p for x in t]
    return [(g(R[k]),g(C[k])) for k in R]
def real(L): return [([x%p for x in v],[x%p for x in v]) for v in L]
def ds(A,B):
    m,n=len(A[0][0]),len(B[0][0]);z=lambda k:[0]*k
    return [(v+z(n),c+z(n)) for v,c in A]+[(z(m)+v,z(m)+c) for v,c in B]
def graph(K): 
    n=len(K);f=lambda i,j:sum(x*y for x,y in zip(K[i][1],K[j][0]))%p==0
    return [[i!=j and f(i,j) and f(j,i) for j in range(n)] for i in range(n)]
def bases(G,d):
    n=len(G);out=[];N=[{j for j in range(n) if G[i][j]} for i in range(n)]
    def rec(c,S):
        if len(c)==d: out.append(tuple(c));return
        if len(c)+len(S)<d: return
        for i in sorted(S): rec(c+[i],{j for j in S if j>i}&N[i])
    rec([],set(range(n)));return out
def col(G,B,S):
    S=set(S);s=Cadical153()
    for i,j in itertools.combinations(sorted(S),2):
        if G[i][j]: s.add_clause([-i-1,-j-1])
    for b in B:
        if S.issuperset(b): s.add_clause([x+1 for x in b])
    r=s.solve();s.delete();return r
def info(name,K):
    d=len(K[0][0]);n=len(K);G=graph(K);B=bases(G,d);E=[(i,j) for i in range(n) for j in range(n) if G[i][j]]
    unc=not col(G,B,range(n));crit=all(col(G,B,set(range(n))-{r}) for r in range(n))
    rows=[]
    for i,j in E: # conj(i).dv_j + dc_i . v_j
        r=[0]*(2*n*d);r[j*d:j*d+d]=K[i][1];r[n*d+i*d:n*d+i*d+d]=K[j][0];rows.append(r)
    rk=nmod_mat(len(rows),2*n*d,[x for r in rows for x in r],p).rank()
    T=[]
    for i in range(n):
        r=[0]*(2*n*d);r[i*d:i*d+d]=K[i][0];T.append(r);r=[0]*(2*n*d);r[n*d+i*d:n*d+i*d+d]=K[i][1];T.append(r)
    for x in range(d):
        for y in range(d):
            r=[0]*(2*n*d)
            for i in range(n): r[i*d+x]=K[i][0][y];r[n*d+i*d+y]=-K[i][1][x]%p
            T.append(r)
    tr=nmod_mat(len(T),2*n*d,[x for r in T for x in r],p).rank()
    print(name,'d',d,'rays',n,'edges',len(E)//2,'bases',len(B),'KS',unc,'critical',crit,'| ker',2*n*d-rk,'triv',tr,'flex',2*n*d-rk-tr,'naive',2*n*d-rk-2*n-d*d+1,flush=True)
def canon(L):
    out=[];s=set()
    for v in L:
        if not any(v): continue
        f=next(x for x in v if x); from_=tuple(x if f>0 else -x for x in v)
        from math import gcd
        g=gcd(*from_);t=tuple(x//g for x in from_)
        if t not in s: s.add(t);out.append(t)
    return out
def ck():
    L=canon(itertools.product((0,1,-1,2,-2),repeat=3));best=None
    G=graph(real(L));B=bases(G,3);print('pool',len(L),len(B),'KS',not col(G,B,range(len(L))))
    rnd=random.Random(3)
    for _ in range(400):
        S=set(range(len(L)));o=list(S);rnd.shuffle(o)
        for r in o:
            if not col(G,B,S-{r}): S.discard(r)
        if best is None or len(S)<len(best): best=S
        if len(best)==31: break
    return [L[i] for i in sorted(best)]
def c18():
    s="0001 0010 1100 1m00 0100 1010 10m0 1m1m 1mm1 0011 1111 010m 1001 100m 01m0 11m1 111m m111"
    return [[{'0':0,'1':1,'m':-1}[c] for c in w] for w in s.split()]
if __name__=="__main__":
  P=peres();Q=peres();C=ck()
  info('Peres',P);info('CK',real(C));info('C18',real(c18()))
  info('P+CK',ds(P,real(C)));info('P+C18',ds(P,real(c18())));info('P+P',ds(P,Q))
