# d=4 raw pool {0,+-1,+-x}: random vertex-critical KS sets at generic x; which use x-rays, and what flex?
import sys,random,time,itertools,cmath

import numpy as np
from pysat.solvers import Cadical153
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'flexlib.py')).read())
def words(x):
    S=[0,1,2,3,4];val=[0,1,-1,x,-x];out={}
    for w in itertools.product(S,repeat=4):
        if not any(w):continue
        v=np.array([val[a] for a in w],complex);k=next(c for c in v if abs(c)>1e-12);u=v/k
        key=tuple(np.round(u,8)+0.0)
        out.setdefault(key,(w,v))
    return [a for a,_ in out.values()],np.array([b for _,b in out.values()])
def crit(X,rng,G):
    n=len(X);A=[set(np.nonzero(G[i])[0].tolist()) for i in range(n)]
    T=[(i,j,k,l) for i in range(n) for j in A[i] if j<i for k in A[i]&A[j] if k<j for l in A[i]&A[j]&A[k] if l<k]
    s=Cadical153()  # var v+1: colour; selector n+v+1: ray present
    for i in range(n):
        for j in A[i]:
            if j<i:s.add_clause([-(i+1),-(j+1),-(n+i+1),-(n+j+1)])
    for t in T:s.add_clause([v+1 for v in t]+[-(n+v+1) for v in t])
    return s,n
def run(x,seed,secs,bias):
    W,X=words(x);N=X/np.linalg.norm(X,axis=1)[:,None];G=np.abs(N.conj()@N.T)<1e-9;np.fill_diagonal(G,False)
    s,n=crit(X,None,G);rng=random.Random(seed);t0=time.time();res={}
    assert not s.solve(assumptions=[n+v+1 for v in range(n)])
    while time.time()-t0<secs:
        usesx=[any(a>=3 for a in w) and any(0<a<3 for a in w) for w in W]
        S=set(range(n));o=list(range(n));rng.shuffle(o);
        if bias:o.sort(key=lambda v:(usesx[v],rng.random()) if rng.random()<bias else (rng.random()<.5,0))
        for v in o:
            if v not in S:continue
            S.discard(v)
            if s.solve(assumptions=[n+u+1 for u in S]):S.add(v)
            else:S={a-n-1 for a in s.get_core()} if len(S)>0 else S
        S=sorted(S);e,f,g=flex(X[S]);nx=sum(usesx[v] for v in S)
        key=(len(S),e,nx,f);res.setdefault(key,[W[v] for v in S])
    return n,int(G.sum()//2),res
if __name__=='__main__':
    x=complex(eval(sys.argv[1]));n,e,res=run(x,int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]))
    print(sys.argv[1],n,e);
    for k in sorted(res,key=lambda k:(-k[3],k[0]))[:14]:print('  rays,pairs,xrays,flex',k)
    import pickle;pickle.dump(res,open(f'g4_{sys.argv[2]}.pkl','wb'))
