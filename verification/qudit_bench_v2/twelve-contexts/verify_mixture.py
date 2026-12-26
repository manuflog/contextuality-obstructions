"""Check that a mixture of low-dimensional strategies (each used as found, or with the two qudits swapped, with equal weight) loses every question of the d=4 game
at most t times as often as white noise does. Then no choice of question weights certifies dimension 16 at noise t. Usage: verify_mixture.py mixture12.npz"""
import numpy as np, sys
V='X1 Z1 Y1 X2 Z2 Y2 P Q R F B E2 E3 E4 E5 H1 H2 A M1 M2 T'.split()
C3=['X1 Z2 P 0','Z1 X2 Q 0','P Q R 0','Y1 Y2 R 0','X1 X2 F 0','Z1 Z2 B 0','X1 Y2 E2 0','Z1 Y2 E3 0','X2 Y1 E4 0','Z2 Y1 E5 0','H1 H2 A 0','H1 Z2 M1 0','H2 Z1 M2 0','M1 M2 T 0','A B T 2']; C2=['X1 H1','X2 H2']
sw={'X1':'X2','Z1':'Z2','Y1':'Y2','P':'Q','E2':'E4','E3':'E5','H1':'H2','M1':'M2'}; sw.update({b:a for a,b in sw.items()}); f=lambda v:sw.get(v,v)
z=np.load(sys.argv[1]); mu=z['mu']; use=range(15) if '17' in sys.argv[1] else [0,1,2,4,5,10,11,12,13,14]; tot={}; dims=set(); err=0; mn=0
for n,m in enumerate(mu):
    B,A3,A2,S=(z[f's{n}_{k}'] for k in ('B','A3','A2','S')); D=len(S); dims.add(D); S=S/np.linalg.norm(S)
    err=max([err]+[np.abs(M.sum(-3)-np.eye(D)).max() for M in (B,A3,A2)]); mn=min([mn]+[np.linalg.eigvalsh((M+np.swapaxes(M.conj(),-1,-2))/2).min() for M in (B,A3,A2)])
    p=lambda M,N:np.trace(S.conj().T@M@S@N.T).real       # <psi| M x N |psi>, psi = sum S_ij |i>|j>
    for i in use:
        *o,c=C3[i].split()
        for k in range(3):
            l=1-sum(p(A3[i][4*x+y],B[V.index(o[k])][(x,y,(x+y+int(c))%4)[k]]) for x in range(4) for y in range(4))
            for g in (str,f): q=(frozenset(map(g,o)),g(o[k])); tot[q]=tot.get(q,0)+m/2*l
    for i,c in enumerate(C2):
        o=c.split()
        for k in range(2):
            l=1-sum(p(A2[i][x],B[V.index(o[k])][(x,2*x%4)[k]]) for x in range(4))
            for g in (str,f): q=(frozenset(map(g,o)),g(o[k])); tot[q]=tot.get(q,0)+m/2*l
noise=lambda v:.5 if v in ('H1','H2','A') else .75
print(sys.argv[1],'strategies',len(mu),'dims',sorted(dims),'weights sum',mu.sum(),'normalisation error %.1e, min eigenvalue %.1e'%(err,mn),'questions',len(tot),'t = %.6f'%max(l/noise(q[1]) for q,l in tot.items()))
