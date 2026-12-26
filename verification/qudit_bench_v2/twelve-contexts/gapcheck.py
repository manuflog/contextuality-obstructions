"""Numerical sanity check of the error budget in the explicit d=4 gap proof (12-context family).
Bob's 15 observables and Alice's 12 measurements are the ideal 16-level ones, each perturbed by an independent small unitary.
Every inequality of the proof is evaluated on the state with eta = 2*sqrt(max per-question loss). Units: eta."""
import numpy as np, itertools, sys
rng=np.random.default_rng(5); D=16
X=np.roll(np.eye(4),1,axis=0).astype(complex); Z=np.diag(1j**np.arange(4)); I=np.eye(4)
x1,z1,x2,z2=np.kron(X,I),np.kron(Z,I),np.kron(I,X),np.kron(I,Z); h1,h2=x1@x1,x2@x2
O=dict(x1=x1,z1=z1,x2=x2,z2=z2,p=x1@z2,q=z1@x2,r=x1@z2@z1@x2,e=x1@x2,b=z1@z2,h1=h1,h2=h2,a=h1@h2,m=h1@z2,n=h2@z1,t=h1@z2@h2@z1)
C=['x1 z2 p','z1 x2 q','p q r','x1 x2 e','z1 z2 b','h1 h2 a','h1 z2 m','h2 z1 n','m n t','a b t','x1 h1','x2 h2']
def pert(s): H=rng.normal(size=(D,D))+1j*rng.normal(size=(D,D)); H=H+H.conj().T; w,u=np.linalg.eigh(H/np.linalg.norm(H,2)); return (u*np.exp(1j*s*w))@u.conj().T
dag=lambda M:M.conj().T
def proj(U): return [sum((1j**(-a*k))*np.linalg.matrix_power(U,k) for k in range(4))/4 for a in range(4)]
def test(s):
    B={}
    for v in O: u=pert(s); B[v]=u@O[v]@dag(u)
    A={}; pm=0
    for c in C:
        u=pert(s)
        for v in c.split():
            A[c,v]=u@O[v]@dag(u); P=proj(A[c,v]); Q=proj(B[v]); pm=max(pm,1-sum(np.trace(P[k]@Q[k]).real for k in range(4))/D)   # maximally entangled state: Alice acts by right multiplication
    eta=2*pm**.5; n=lambda M:np.linalg.norm(M)/D**.5/eta
    b=lambda w:np.linalg.multi_dot([np.eye(D),np.eye(D)]+[dag(B[t[:-1]]) if t.endswith("'") else B[t] for t in w.split()]); W=lambda w:b(w)
    # Alice operators act as M -> M A ; words transferred reverse order automatically
    U=lambda: A[C[0],'x1']  # placeholder
    R=[('transfer',max(n(B[v]-A[c,v]) for c in C for v in c.split()),1),
       ('h1 z1 = - z1 h1',max(n(W('h1 z1')+W('z1 h1')),n(W('h2 z2')+W('z2 h2'))),18),
       ('h1 x2 = x2 h1',max(n(W('h1 x2')-W('x2 h1')),n(W('h2 x1')-W('x1 h2'))),18),
       ('x1x1z1 = -z1x1x1',max(n(W('x1 x1 z1')+W('z1 x1 x1')),n(W('x2 x2 z2')+W('z2 x2 x2'))),26),
       ('x1z1z2x2 = z1x1x2z2',n(W('x1 z1 z2 x2')-W('z1 x1 x2 z2')),28),
       ('x1z1z1 = -z1z1x1',max(n(W('x1 z1 z1')+W('z1 z1 x1')),n(W('x2 z2 z2')+W('z2 z2 x2'))),246)]
    Bw=[np.linalg.matrix_power(B['x1'],i)@np.linalg.matrix_power(B['z1'],j)@np.linalg.matrix_power(B['x2'],k)@np.linalg.matrix_power(B['z2'],l) for i,j,k,l in itertools.product(range(4),repeat=4)]
    V=np.array([M.ravel() for M in Bw])/D**.5; G=np.abs(V.conj()@V.T); np.fill_diagonal(G,0)
    R.append(('largest overlap of two of the 256 vectors',G.max()/eta,1315)); return eta,R
for s in (1e-2,1e-3,1e-4):
    eta,R=test(s); print('perturbation',s,'eta',round(eta,7)); 
    for a,v,bd in R: print('   %-45s %8.3f <= %d %s'%(a,v,bd,'ok' if v<=bd else 'FAIL'))
e=1e-12
for name,w in (('12 contexts',36),('17 contexts',51)):
    eta=2*(w*e)**.5; o=1315*eta; tr=256*(1-24*eta); tr2=256+256*255*o*o; print(name,'eps',e,'eta',eta,'overlap bound',o,'rank >=',tr*tr/tr2,'> 225')
