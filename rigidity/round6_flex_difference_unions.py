import numpy as np
from itertools import combinations,product,permutations
rng=np.random.default_rng(3)
def fl(V):
    V=V/np.linalg.norm(V,axis=1)[:,None];n,d=V.shape;G=abs(V@V.T);E=[(i,j) for i,j in combinations(range(n),2) if G[i,j]<1e-9];o=[]
    for s in(1,-1):
        J=np.zeros((len(E),d*n))
        for k,(i,j) in enumerate(E):J[k,d*i:d*i+d]=V[j];J[k,d*j:d*j+d]=s*V[i]
        o.append(np.linalg.matrix_rank(J,1e-8))
    T=[]
    for i in range(n):
        x=np.zeros((n,d));x[i]=V[i];T.append(x.ravel())
    for a in range(d):
        for b in range(a+1):
            S=np.zeros((d,d));S[a,b]=S[b,a]=1;T.append((V@S).ravel())
    t=np.linalg.matrix_rank(np.array(T),1e-8);a=d*n-o[0]-n-d*(d-1)//2;b=d*n-o[1]-t;return n,len(E),'r',int(n+d*(d+1)//2-t),'R',int(a),'skew',int(b),'diff',int(a-b)
P=set()
for v in ((1,0,0),(0,1,1),(0,1,2**.5),(1,1,2**.5)):
    for p in permutations(v):
        for s in product((1,-1),repeat=3):
            w=tuple(a*b+0. for a,b in zip(p,s));f=next(x for x in w if x);P.add(tuple(round(x*np.sign(f),9)+0. for x in w))
P=np.array(sorted(P));P[abs(abs(P)-2**.5)<1e-6]=2**.5*np.sign(P[abs(abs(P)-2**.5)<1e-6])
Q=np.array([(0,1,0),(0,1,1),(0,2,-1),(1,0,0),(1,0,1),(1,1,-1),(1,1,2),(1,-2,2),(2,0,-1),(2,-1,-2)],float)
rot=lambda:np.linalg.qr(rng.normal(size=(3,3)))[0]
print('Petersen',fl(Q))
for k in (0,1,3,4):print('Peres +',k,fl(np.vstack([P]+[Q@rot() for _ in range(k)])))
I=np.eye(3);print('ONB',fl(I),'two rotated ONB',fl(np.vstack([I,I@rot()])),'(rule 1-d would give -2)')
print('--- m Peres, k Petersen: predicted 2-3m+k')
for m,k in ((2,0),(3,0),(0,2),(0,3),(2,2),(1,3)):
    r=fl(np.vstack([P@rot() for _ in range(m)]+[Q@rot() for _ in range(k)]));print(m,k,r[-1],2-3*m+k)
