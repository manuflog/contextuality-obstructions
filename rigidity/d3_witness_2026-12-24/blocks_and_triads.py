import numpy as np,itertools
def orb(L,d):
    o=[]
    for v in L:
        for p in set(itertools.permutations(v)):
            for s in itertools.product((1,-1),repeat=d):
                w=np.array([a*b for a,b in zip(p,s)],float)
                if not any(abs(abs(w@u)-np.linalg.norm(w)*np.linalg.norm(u))<1e-9 for u in o):o.append(w)
    return np.array(o)
r2=2**.5
S={'ONB':np.eye(3),'YuOh':orb([(1,0,0),(0,1,1),(1,1,1)],3),'Peres33':orb([(0,0,1),(0,1,1),(0,1,r2),(1,1,r2)],3),'Peres24':orb([(1,0,0,0),(1,1,0,0),(1,1,1,1)],4),
 'path3':np.array([[1,0,0],[0,1,0],[1,0,2.]]),'ONB4':np.eye(4)}
rk=lambda M:np.linalg.matrix_rank(M,1e-9)
for k,V in S.items():
    n,d=V.shape;E=[(i,j) for i in range(n) for j in range(i) if abs(V[i]@V[j])<1e-9];A=np.zeros((len(E),n*d));B=A.copy()
    for q,(i,j) in enumerate(E):A[q,d*i:d*i+d]=V[j];A[q,d*j:d*j+d]=V[i];B[q,d*i:d*i+d]=-V[j];B[q,d*j:d*j+d]=V[i]
    sy=[(a,b) for a in range(d) for b in range(a+1)];C=[]
    for a,b in sy:
        M=np.zeros((d,d));M[a,b]=M[b,a]=1;C.append(np.concatenate([(M@v)-(v@M@v)/(v@v)*v for v in V]))
    r=len(sy)-rk(np.array(C));cl=[c for c in itertools.combinations(range(n),d) if all(abs(V[i]@V[j])<1e-9 for i,j in itertools.combinations(c,2))] if n<34 else []
    I=np.array([[v in c for v in range(n)] for c in cl],float) if cl else np.zeros((1,n))
    print(k,'n',n,'E',len(E),'rankA',rk(A),'rankB',rk(B),'r',r,'excess',d-r-rk(A)+rk(B),'bases',len(cl),'ones in span',bool(cl) and rk(np.vstack([I,np.ones(n)]))==rk(I))
