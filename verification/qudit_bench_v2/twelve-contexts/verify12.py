"""Independent scoring of saved strategies for the d=4 game. Usage: verify12.py file.npz [...]
Arrays: B[21 observables,4 outcomes,D,D], A3[15 contexts,16 outcome pairs], A2[2,4], S[D,D] (state sum S_ij |i>|j>).
Win probability is computed outcome by outcome from the full state vector, without the search code."""
import numpy as np, sys
V='X1 Z1 Y1 X2 Z2 Y2 P Q R F B E2 E3 E4 E5 H1 H2 A M1 M2 T'.split()
C3=['X1 Z2 P 0','Z1 X2 Q 0','P Q R 0','Y1 Y2 R 0','X1 X2 F 0','Z1 Z2 B 0','X1 Y2 E2 0','Z1 Y2 E3 0','X2 Y1 E4 0','Z2 Y1 E5 0','H1 H2 A 0','H1 Z2 M1 0','H2 Z1 M2 0','M1 M2 T 0','A B T 2']
twelve=[0,1,2,4,5,10,11,12,13,14]
for f in sys.argv[1:]:
    z=np.load(f); B,A3,A2,S=(z[k] for k in ('B','A3','A2','S')); D=len(S); I=np.eye(D)
    err=max(np.abs(M.sum(-3)-I).max() for M in (B,A3,A2)); mn=min(np.linalg.eigvalsh((M+np.swapaxes(M.conj(),-1,-2))/2).min() for M in (B,A3,A2))
    psi=S.ravel()/np.linalg.norm(S); pr=lambda M,N:np.vdot(psi,np.kron(M,N)@psi).real
    def ctx(i):
        *o,c=C3[i].split(); t=0
        for k in range(3):
            for x in range(4):
                for y in range(4): t+=pr(A3[i][4*x+y],B[V.index(o[k])][(x,y,(x+y+int(c))%4)[k]])
        return t/3
    p2=[sum(pr(A2[i][x],B[V.index(a)][x])+pr(A2[i][x],B[V.index(b)][2*x%4]) for x in range(4))/2 for i,(a,b) in enumerate((('X1','H1'),('X2','H2')))]
    P=[ctx(i) for i in range(15)]
    print(f,'D',D,'normalisation error %.1e min eigenvalue %.1e'%(err,mn),'12-context score %.8f'%((sum(P[i] for i in twelve)+sum(p2))/12),'17-context score %.8f'%((sum(P)+sum(p2))/17))
