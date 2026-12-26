"""See-saw LOWER bounds on the d=4 score of F_4 reachable with local dimension D (two-party, maximally entangled state
of rank D, real-time heuristics). Contexts: Alice gets PVM over solutions; Bob d-outcome PVMs per observable.
Score = mean over (context, member) of P(consistent). Alice always answers a string that satisfies the context."""
import numpy as np, sys, itertools, time
d=4; h=2
V=['X1','Z1','Y1','X2','Z2','Y2','P','Q','R','XX','B','E','F','E2','F2','H1','H2','A','M1','M2','T']; ix={v:i for i,v in enumerate(V)}
C=[('X1','Z2','P',0),('Z1','X2','Q',0),('P','Q','R',0),('Y1','Y2','R',0),('X1','X2','XX',0),('Z1','Z2','B',0),('X1','Y2','E',0),('Z1','Y2','F',0),
 ('X2','Y1','E2',0),('Z2','Y1','F2',0),('X1','H1','2',0),('X2','H2','2',0),('H1','H2','A',0),('H1','Z2','M1',0),('H2','Z1','M2',0),('M1','M2','T',0),('A','B','T',2)]
which=sys.argv[2] if len(sys.argv)>2 else 'F'
if which=='sq': C=[c for c in C if c[:3] in [('H1','H2','A'),('Z1','Z2','B'),('H1','Z2','M1'),('H2','Z1','M2'),('M1','M2','T'),('A','B','T')]]
S=[]
for a,b,c,s in C:
    if c=='2': S.append(([ix[a],ix[b]],[(x,2*x%d) for x in range(d)]))
    else: S.append(([ix[a],ix[b],ix[c]],[(x,y,(x+y+s)%d) for x in range(d) for y in range(d)]))
D=int(sys.argv[1]); T=float(sys.argv[3]) if len(sys.argv)>3 else 50
rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 0)
def improve(W,P,it=4):
    W=np.asarray(W); W=W/np.trace(W.sum(0)).real*D; I=np.eye(D)
    for _ in range(it):
        N=W@(P+1e-10*I)@W; N=(N+N.conj().transpose(0,2,1))/2; e,u=np.linalg.eigh(N.sum(0)); r=(u/np.sqrt(np.maximum(e,1e-14*e.max())))@u.conj().T
        P=r@N@r; P=(P+P.conj().transpose(0,2,1))/2
    return P
def rand(k):
    G=[g@g.conj().T for g in rng.normal(size=(k,D,D))+1j*rng.normal(size=(k,D,D))]; s=sum(G); e,u=np.linalg.eigh(s); r=(u/np.sqrt(e))@u.conj().T
    return np.array([r@g@r for g in G])
def pvm(U):
    # d-outcome PVM: snap eigenphases of a unitary to nearest d-th root
    from scipy.linalg import schur
    T_,Q=schur(U,output='complex'); k=np.round(np.angle(np.diag(T_))*d/2/np.pi).astype(int)%d
    return np.array([(Q*(k==a))@Q.conj().T for a in range(d)])
def pair(kind):
    if kind==4: return np.roll(np.eye(4),1,axis=0).astype(complex),np.diag(1j**np.arange(4))
    if kind==2: return np.diag([1,1j]),np.array([[0,1],[1,0]],complex)
    if kind==3: # compression of the 4-level pair
        w=np.exp(2j*np.pi/3); return np.roll(np.eye(3),1,axis=0).astype(complex),np.diag([1,1j,-1])
    if kind==1: return np.eye(1,dtype=complex),np.eye(1,dtype=complex)
def structured(k1,k2):
    (a,b),(c,e)=pair(k1),pair(k2); I1,I2=np.eye(k1),np.eye(k2)
    X1,Z1,X2,Z2=np.kron(a,I2),np.kron(b,I2),np.kron(I1,c),np.kron(I1,e)
    t=np.exp(-1j*np.pi/4); Y1,Y2=X1@Z1*t,X2@Z2/t
    U=dict(X1=X1,Z1=Z1,Y1=Y1,X2=X2,Z2=Z2,Y2=Y2,P=X1@Z2,Q=Z1@X2,R=X1@Z2@Z1@X2,XX=X1@X2,B=Z1@Z2,E=X1@Y2,F=Z1@Y2,E2=X2@Y1,F2=Z2@Y1,H1=X1@X1,H2=X2@X2,A=X1@X1@X2@X2,M1=X1@X1@Z2,M2=X2@X2@Z1,T=X1@X1@Z2@X2@X2@Z1)
    return np.array([pvm(U[v]) for v in V])
PAIRS={1:[(1,1)],2:[(2,1)],3:[(3,1)],4:[(2,2),(4,1)],6:[(3,2)],8:[(4,2),(2,4)],9:[(3,3)],12:[(4,3)],16:[(4,4)]}
# game: pick context uniformly, then a member uniformly
best=0; t0=time.time(); runs=0; bestper=None
while time.time()-t0<T:
    B=np.array([rand(d) for _ in V]); A=[rand(len(sol)) for _,sol in S]; old=0
    if runs%3<2 and D in PAIRS:
        eps=[0,.05,.2,.5][(runs//3)%4]; q=PAIRS[D][(runs%3)%len(PAIRS[D])]; B=(1-eps)*structured(*q)+eps*B
    for it in range(4000):
        for i,(vs,sol) in enumerate(S):
            W=[sum(B[v][x] for v,x in zip(vs,a))/len(vs)+1e-9*np.eye(D) for a in sol]; A[i]=np.array(improve(W,A[i]))
        for v in range(len(V)):
            W=np.zeros((d,D,D),complex)
            for i,(vs,sol) in enumerate(S):
                if v in vs:
                    k=vs.index(v)
                    for j,a in enumerate(sol): W[a[k]]+=A[i][j]/len(vs)
            if abs(W).max()>0: B[v]=np.array(improve(W+1e-9*np.eye(D),B[v]))
        if it%25==0:
            per=[sum(np.trace(A[i][j]@sum(B[v][x] for v,x in zip(vs,a))).real for j,a in enumerate(sol))/D/len(vs) for i,(vs,sol) in enumerate(S)]
            val=np.mean(per)
            if val-old<1e-7 or time.time()-t0>T: break
            old=val
    if val>best and D in(4,8): np.savez(f"strat{D}.npz",B=B,**{f"A{i}":a for i,a in enumerate(A)})
    log=globals().setdefault('LOG',[]); log.append(round(old,5)); runs+=1
    if val>best: best=val; bestper=per
if bestper: print(f"{which} D={D} runs={runs} best={best:.6f} per-context min={min(bestper):.4f}",flush=True)
print("   runs:",LOG[:14])
