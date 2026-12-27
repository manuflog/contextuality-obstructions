# independent numpy check: explicit matrices, no shared code
import numpy as np, itertools, math
def XZ(N,j=1):
    w=np.exp(2j*np.pi*j/N); X=np.roll(np.eye(N),1,axis=0).astype(complex); Z=np.diag(w**np.arange(N)); return X,Z
def ctx_family(d,N,j=1):
    """operators from level-N Weyl pair with commutator exp(2 pi i j/N); tau chosen so (tau XZ)^d=1"""
    X,Z=XZ(N,j); I=np.eye(N); h=d//2; mp=np.linalg.matrix_power
    Y=X@Z; e=np.linalg.matrix_power(Y,d)[0,0]; t=e**(-1/d); Y=Y*t
    X1,X2,Z1,Z2,Y1=(np.kron(X,I),np.kron(I,X),np.kron(Z,I),np.kron(I,Z),np.kron(Y,I))
    P,Q=X1@Z2,Z1@X2; R=P@Q; Y2=np.linalg.inv(Y1)@R
    H1,H2=mp(X1,h),mp(X2,h); A,B,M1,M2=H1@H2,Z1@Z2,H1@Z2,H2@Z1; T=M1@M2
    ctx=[(X1,Z2,P),(Z1,X2,Q),(P,Q,R),(Y1,Y2,R),(X1,X2,X1@X2),(Z1,Z2,B),(X1,Y2,X1@Y2),(Z1,Y2,Z1@Y2),(X2,Y1,X2@Y1),(Z2,Y1,Z2@Y1),(X1,X1,mp(X1,2)),(X2,X2,mp(X2,2)),(H1,H2,A),(H1,Z2,M1),(H2,Z1,M2),(M1,M2,T),(A,B,T)]
    sg=[0]*16+[1]; bad=0
    for (a,b,c),s in zip(ctx,sg):
        for u,v in((a,b),(a,c),(b,c)): bad=max(bad,abs(u@v-v@u).max())
        bad=max(bad,abs(a@b-(-1)**s*c).max(),*[abs(mp(u,d)-np.eye(N*N)).max() for u in(a,b,c)])
    # outcome distribution of (Z1,Z2) on the maximally mixed state, outcomes as d-th roots
    c={}
    for a,b in zip(np.diag(Z1),np.diag(Z2)):
        k=(round(np.angle(a)*d/2/np.pi)%d,round(np.angle(b)*d/2/np.pi)%d); c[k]=c.get(k,0)+1/N**2
    return bad,-math.log2(max(c.values()))
for d in (2,4,6,8,10,12):
    for j in range(1,d,2):
        g=math.gcd(j,d); N=d//g; bad,H=ctx_family(d,N,j//g)
        print(f"d={d} commutator w^{j}: {N}-level pair, residual {bad:.0e}, H_min(Z1,Z2)={H:.3f} bits")
    v=(d&-d).bit_length()-1; print(f"   -> minimum over blocks should be 2v={2*v}")
# square bound: direct exhaustion of all nine cells mod row/column gauge-free, integers only
for d in (2,4,6):
    c=np.cos(2*np.pi*np.arange(d)/d); g=np.indices((d,)*9,dtype=np.int8).reshape(9,-1) if d<=6 else None
    S=0
    for k in((0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7)): S=S+c[(g[k[0]]+g[k[1]]+g[k[2]])%d].astype(np.float32)
    S=S+c[(g[2]+g[5]+g[8]+d//2)%d]; print("exhaustive 9-cell max d=%d: %.6f"%(d,S.max())); del g,S
# larger d: scipy MILP, no use of the closed form
from scipy.optimize import milp,LinearConstraint,Bounds
for d in (8,16,32,64):
    # one-hot deficit per context, signed sum = d/2 + d t
    n=6*d+1; cost=np.r_[-np.tile(np.cos(2*np.pi*np.arange(d)/d),6),0]; A=np.zeros((7,n)); lo=np.ones(7)
    for i in range(6): A[i,i*d:(i+1)*d]=1; A[6,i*d:(i+1)*d]=np.arange(d)*(1 if i<3 else -1)
    A[6,-1]=-d; lo[6]=d//2
    r=milp(cost,constraints=LinearConstraint(A,lo,lo),integrality=np.ones(n),bounds=Bounds(np.r_[np.zeros(n-1),-4],np.r_[np.ones(n-1),4]),options=dict(time_limit=30))
    print("MILP max d=%d: %.6f (%s)"%(d,-r.fun,r.status))
# Qassim-Wallman Table I, even D: signs of rows/columns
for D in (2,4,6,8,10,12):
    t=D//2; X,Z=XZ(D); mp=np.linalg.matrix_power; p=lambda M,k:mp(M,k%D); K=np.kron; I=np.eye(D)
    if t%2: G=[[K(p(Z,t),p(X,t)),K(p(X,t),p(Z,t)),K(p(X,t)@p(Z,t),p(Z,t)@p(X,t))],[K(p(Z,t),I),K(I,p(Z,t)),K(p(Z,t),p(Z,t))],[K(I,p(X,t)),K(p(X,t),I),K(p(X,t),p(X,t))]]
    else: G=[[K(p(Z,t+1),p(X,t+1)),K(p(X,t),p(Z,t)),K(p(X,t)@p(Z,t-1),p(Z,t)@p(X,t-1))],[K(p(Z,t-1),I),K(I,p(Z,t)),K(p(Z,t+1),p(Z,t))],[K(I,p(X,t-1)),K(p(X,t),I),K(p(X,t),p(X,t+1))]]
    L=G+[list(c) for c in zip(*G)]; out=[]
    for a,b,c in L:
        assert max(abs(u@v-v@u).max() for u,v in((a,b),(a,c),(b,c)))<1e-9
        P=a@b@c; out.append(np.round(P[0,0],3) if abs(P-P[0,0]*np.eye(D*D)).max()<1e-9 else None)
    print("QW Table I D=%d, products rows|cols:"%D,[None if o is None else complex(o) for o in out])
