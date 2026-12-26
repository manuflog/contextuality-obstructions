"""Recompute the winning probability from saved POVMs on the full D*D state vector; checks POVM validity."""
import numpy as np, sys
C=[('X1','Z2','P',0),('Z1','X2','Q',0),('P','Q','R',0),('Y1','Y2','R',0),('X1','X2','E1',0),('Z1','Z2','B',0),('X1','Y2','E2',0),('Z1','Y2','E3',0),('X2','Y1','E4',0),('Z2','Y1','E5',0),('X1','H1',None,0),('X2','H2',None,0),('H1','H2','A',0),('H1','Z2','M1',0),('H2','Z1','M2',0),('M1','M2','T',0),('A','B','T',2)]
V=['X1','Z1','Y1','X2','Z2','Y2','P','Q','R','E1','B','E2','E3','E4','E5','H1','H2','A','M1','M2','T']
f=np.load(sys.argv[1],allow_pickle=False); B=f['B']; D=B.shape[-1]; I=np.eye(D); psi=I.reshape(-1)/D**.5
def fix(P):
    P=(P+P.conj().transpose(0,2,1))/2; e,u=np.linalg.eigh(P); P=(u*np.maximum(e,0)[:,None,:])@u.conj().transpose(0,2,1)
    w,q=np.linalg.eigh(P.sum(0)); r=(q/np.sqrt(w))@q.conj().T; return r@P@r
B=np.array([fix(b) for b in B]); tot=0; err=0
for i,(a,b,c,s) in enumerate(C):
    A=fix(f[f'A{i}']); err=max(err,abs(A.sum(0)-I).max())
    sol=[(x,2*x%4) for x in range(4)] if c is None else [(x,y,(x+y+s)%4) for x in range(4) for y in range(4)]
    mem=[a,b] if c is None else [a,b,c]
    for k,v in enumerate(mem):
        op=sum(np.kron(A[n],B[V.index(v)][o[k]].T) for n,o in enumerate(sol)); tot+=(psi.conj()@op@psi).real/len(mem)/17
print("local dim",D,"win prob %.8f"%tot,"POVM error %.1e"%err)
