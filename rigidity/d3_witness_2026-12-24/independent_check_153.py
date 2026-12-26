import numpy as np, itertools
from pysat.solvers import Cadical153 as S
V=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'set153.npy')); V=V/np.linalg.norm(V,axis=1)[:,None]; n=len(V)
G=np.abs(V@V.T); E=[(i,j) for i in range(n) for j in range(i+1,n) if G[i,j]<1e-8]
print('pairs',len(E),'next smallest',min(G[i,j] for i in range(n) for j in range(i+1,n) if G[i,j]>=1e-8))
adj={i:set() for i in range(n)}
for i,j in E: adj[i].add(j); adj[j].add(i)
T=[(a,b,c) for a,b in E for c in adj[a]&adj[b] if c>b]
print('triads',len(T))
SP=V.T@V; print('sumP eig',np.round(np.linalg.eigvalsh(SP),9))
def col(skip):
    s=S(); keep=[i for i in range(n) if i!=skip]
    for t in T:
        if skip in t: continue
        s.add_clause([x+1 for x in t])
    for i,j in E:
        if skip not in (i,j): s.add_clause([-(i+1),-(j+1)])
    return s.solve()
print('uncolorable',not col(-1),'critical',all(col(k) for k in range(n)))
# real flex: unknowns x_i in R^3, rows v_i.x_j+v_j.x_i=0, v_i.x_i=0, minus so(3)
J=np.zeros((len(E)+n,3*n))
for r,(i,j) in enumerate(E): J[r,3*i:3*i+3]=V[j]; J[r,3*j:3*j+3]=V[i]
for i in range(n): J[len(E)+i,3*i:3*i+3]=V[i]
s=np.linalg.svd(J,compute_uv=False); rk=(s>1e-8*s[0]).sum(); print('rank',rk,'gap',s[rk-1],s[rk] if rk<len(s) else None)
flex=3*n-rk-3; print('flex_R',flex)
_,_,Vt=np.linalg.svd(J); K=Vt[rk:]          # kernel incl. trivial
D=np.array([[ (np.outer(k.reshape(n,3)[i],V[i])+np.outer(V[i],k.reshape(n,3)[i])).sum(0) if False else 0 for i in []] for k in []])
dS=[]
for k in K:
    X=k.reshape(n,3); M=X.T@V+V.T@X; dS.append((M-np.trace(M)/3*np.eye(3))[np.triu_indices(3)])
print('rank of trace-free d(sumP) over flexes',np.linalg.matrix_rank(np.array(dS),1e-8))
