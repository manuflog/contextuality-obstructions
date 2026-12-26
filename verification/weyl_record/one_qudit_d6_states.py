# d=6 one qudit = qubit x qutrit: contextual fraction of a state on the 3x4 Weyl contexts, by LP (own code)
import numpy as np, itertools
from scipy.optimize import linprog
w=np.exp(2j*np.pi/3); X2=np.array([[0,1],[1,0]],complex); Z2=np.diag([1,-1]).astype(complex)
X3=np.roll(np.eye(3),1,axis=0).astype(complex); Z3=np.diag([1,w,w*w])
def pr(U):
    l,v=np.linalg.eig(U); q,_=np.linalg.qr(v); return [np.outer(q[:,i],q[:,i].conj()) for i in range(len(l))]
A=[pr(X2),pr(Z2),pr(1j*X2@Z2)]; B=[pr(X3),pr(Z3),pr(X3@Z3),pr(X3@Z3@Z3)]
G=list(itertools.product(*[range(2)]*3,*[range(3)]*4)); rows=[]; ops=[]
for i in range(3):
    for j in range(4):
        for a in range(2):
            for b in range(3): rows.append([g[i]==a and g[3+j]==b for g in G]); ops.append(np.kron(A[i][a],B[j][b]))
M=np.array(rows,float); ops=np.array(ops); rng=np.random.default_rng(0); best=0
for t in range(12):
    v=rng.normal(size=6)+1j*rng.normal(size=6); v/=np.linalg.norm(v)
    for _ in range(25):
        p=np.einsum('i,kij,j->k',v.conj(),ops,v).real
        r=linprog(-np.ones(len(G)),A_ub=M,b_ub=p,method='highs'); cf=1+r.fun; y=-r.ineqlin.marginals
        T=np.einsum('k,kij->ij',y,ops); l,u=np.linalg.eigh(T); v=u[:,0]     # dual improvement: noncontextual part <= <T>
    best=max(best,cf)
print('largest contextual fraction found at d=6: %.4f'%best)
