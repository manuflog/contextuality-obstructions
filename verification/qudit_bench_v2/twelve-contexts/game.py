"""d=4 game: fast see-saw over Alice/Bob POVMs and the shared state (any Schmidt coefficients). Lower bounds only."""
import numpy as np, time, sys
from scipy.linalg import schur
d=4
V=['X1','Z1','Y1','X2','Z2','Y2','P','Q','R','E1','B','E2','E3','E4','E5','H1','H2','A','M1','M2','T']; ix={v:i for i,v in enumerate(V)}
C3=[('X1','Z2','P',0),('Z1','X2','Q',0),('P','Q','R',0),('Y1','Y2','R',0),('X1','X2','E1',0),('Z1','Z2','B',0),('X1','Y2','E2',0),('Z1','Y2','E3',0),('X2','Y1','E4',0),('Z2','Y1','E5',0),('H1','H2','A',0),('H1','Z2','M1',0),('H2','Z1','M2',0),('M1','M2','T',0),('A','B','T',2)]
C2=[('X1','H1'),('X2','H2')]
I3=np.array([[ix[v] for v in c[:3]] for c in C3]); S3=np.array([[(x,y,(x+y+c[3])%4) for x in range(4) for y in range(4)] for c in C3])
I2=np.array([[ix[v] for v in c] for c in C2]); S2=np.array([(x,2*x%4) for x in range(4)])
MEM=[(i,k) for i in range(15) for k in range(3)]+[(15+i,k) for i in range(2) for k in range(2)]   # 49 (context,member) pairs
UNI=np.array([1/51]*45+[1/34]*4)
BIN={ix['H1'],ix['H2'],ix['A']}
NOISE=np.array([.5 if (I3[i][k] if i<15 else I2[i-15][k]) in BIN else .75 for i,k in MEM])  # loss on white noise
H=lambda M:np.swapaxes(M.conj(),-1,-2)
def povm(W,P,it=2):
    D=W.shape[-1]; I=np.eye(D); n=W.shape[-3]
    W=W/np.maximum(np.linalg.norm(W.sum(-3),axis=(-2,-1))[...,None,None,None],1e-200)+1e-9*I
    for _ in range(it):
        N=W@(P+1e-9*I)@W; N=(N+H(N))/2; e,u=np.linalg.eigh(N.sum(-3)); f=np.maximum(e,1e-11*e[...,-1:])
        r=(u/np.sqrt(f)[...,None,:])@H(u); P=r[...,None,:,:]@N@r[...,None,:,:]; P=(P+H(P))/2
        P=P+((I-P.sum(-3))/n)[...,None,:,:]
    return P
def sweep(B,A3,A2,S,w):
    w3=w[:45].reshape(15,3); w2=w[45:].reshape(2,2); D=S.shape[0]
    SB=S@np.swapaxes(B,-1,-2)@H(S)
    W3=sum(w3[:,k,None,None,None]*SB[I3[:,k,None],S3[:,:,k]] for k in range(3)); W2=sum(w2[:,k,None,None,None]*SB[I2[:,k,None],S2[None,:,k]] for k in range(2))
    e=1e-10*np.eye(D); A3=povm(W3+e*0+1e-12*np.eye(D),A3); A2=povm(W2+1e-12*np.eye(D),A2)
    G=np.zeros_like(B)
    for k in range(3): np.add.at(G,(I3[:,k,None],S3[:,:,k]),w3[:,k,None,None,None]*A3)
    for k in range(2): np.add.at(G,(I2[:,k,None],np.broadcast_to(S2[None,:,k],(2,4))),w2[:,k,None,None,None]*A2)
    GB=np.swapaxes(H(S)@G@S,-1,-2); B=povm(GB+1e-12*np.eye(D),B)
    # state: power step on the (PSD) game operator
    S=(G@S@np.swapaxes(B,-1,-2)).sum((0,1)); val=np.linalg.norm(S); return B,A3,A2,S/val
def losses(B,A3,A2,S):
    SB=S@np.swapaxes(B,-1,-2)@H(S); out=[]
    for i,k in MEM:
        if i<15: p=np.einsum('nab,nba->',A3[i],SB[I3[i,k]][S3[i,:,k]])
        else: p=np.einsum('nab,nba->',A2[i-15],SB[I2[i-15,k]][S2[:,k]])
        out.append(1-p.real)
    return np.array(out)
def pvm(U):
    T,Q=schur(U,output='complex'); k=np.round(np.angle(np.diag(T))*2/np.pi).astype(int)%4
    return np.array([(Q*(k==a))@Q.conj().T for a in range(4)])
def weyl(n):
    if n==4: return np.roll(np.eye(4),1,axis=0).astype(complex),np.diag(1j**np.arange(4))
    if n==2: return np.diag([1,1j]),np.array([[0,1],[1,0]],complex)
    if n==1: return np.eye(1,dtype=complex),np.eye(1,dtype=complex)
def ops(p1,p2):
    (a,b),(c,e)=weyl(p1),weyl(p2); X1,Z1,X2,Z2=np.kron(a,np.eye(p2)),np.kron(b,np.eye(p2)),np.kron(np.eye(p1),c),np.kron(np.eye(p1),e)
    t=np.exp(-1j*np.pi/4); Y1,Y2=X1@Z1*t,X2@Z2/t; h=X1@X1; g=X2@X2; P=X1@Z2; Q=Z1@X2
    U=dict(X1=X1,Z1=Z1,Y1=Y1,X2=X2,Z2=Z2,Y2=Y2,P=P,Q=Q,R=P@Q,E1=X1@X2,B=Z1@Z2,E2=X1@Y2,E3=Z1@Y2,E4=X2@Y1,E5=Z2@Y1,H1=h,H2=g,A=h@g,M1=h@Z2,M2=g@Z1,T=h@Z2@g@Z1)
    return np.array([pvm(U[v]) for v in V])
def start(D,kind,rng,eps):
    g=rng.normal(size=(21,4,D,D))+1j*rng.normal(size=(21,4,D,D)); R=povm(g@H(g),np.broadcast_to(np.eye(D)/4,(21,4,D,D)).copy(),1)
    if kind=='rand': return R
    if kind=='det':
        B=np.zeros((21,4,D,D),complex); B[:,0]=np.eye(D)
    elif kind=='comp':   # compression of the ideal 16-level strategy
        q,_=np.linalg.qr(rng.normal(size=(16,D))+1j*rng.normal(size=(16,D))) if rng.random()<.5 else (np.eye(16)[:,rng.permutation(16)[:D]],0)
        B=H(q)@ops(4,4)@q
    elif isinstance(kind,tuple) and len(kind)==2: B=ops(*kind)
    else: # direct sum of blocks ((a,b),(c,e),...)
        B=np.zeros((21,4,D,D),complex); o=0
        for q in kind[0]: n=q[0]*q[1]; B[:,:,o:o+n,o:o+n]=ops(*q); o+=n
    return povm((1-eps)*B+eps*R+1e-9*np.eye(D),(1-eps)*B+eps*R,1)
def run(D,kind,rng,eps,w=UNI,tmax=20,tol=1e-9,smin=0.02):
    B=start(D,kind,rng,eps); A3=np.broadcast_to(np.eye(D)/16,(15,16,D,D)).astype(complex); A2=np.broadcast_to(np.eye(D)/4,(2,4,D,D)).astype(complex)
    S=np.eye(D)/D**.5+0j; old=0; t=time.time(); it=0
    while time.time()-t<tmax:
        B,A3,A2,S=sweep(B,A3,A2,S,w); it+=1
        if it%50==0:
            v=1-w@losses(B,A3,A2,S)/w.sum()
            if v-old<tol*50: break
            old=v
    return 1-w@losses(B,A3,A2,S)/w.sum(),(B,A3,A2,S)
