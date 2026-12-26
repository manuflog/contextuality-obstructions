#!/usr/bin/env python3
"""Paper B, definition of value assignment (Dec 2026): a 13-context family at d=4, m=2 whose
context equations have a Z_4 solution, but none in which every value is an eigenvalue (EXACT,
exhaustive backtracking). Reads paperB_eigen_example_d4.txt. Requires numpy."""
import numpy as np, ast, os
d,m=4,2
src=os.path.join(os.path.dirname(os.path.abspath(__file__)),'paperB_eigen_example_d4.txt')
lines=open(src).read().split('\n')[1:14]
C=[ast.literal_eval(l.split(' product')[0]) for l in lines]; S=[int(l.split('omega^')[1].split()[0]) for l in lines]
X=np.roll(np.eye(d),1,0); Z=np.diag(np.exp(2j*np.pi*np.arange(d)/d)); tau=np.exp(1j*np.pi/d)
def W(v):
    q=sum(v[2*i]*v[2*i+1] for i in range(m)); M=np.eye(1)
    for i in range(m): M=np.kron(M,np.linalg.matrix_power(X,v[2*i])@np.linalg.matrix_power(Z,v[2*i+1]))
    return tau**(-q)*M
for c,s in zip(C,S): assert np.allclose(W(c[0])@W(c[1])@W(c[2]),np.exp(2j*np.pi*s/d)*np.eye(d**m))
obs=sorted({v for c in C for v in c})
def eig(v):
    ks=set()
    for z in np.linalg.eigvals(W(v)):
        k=np.angle(z)/(2*np.pi/d)
        if abs(k-round(k))<1e-9: ks.add(round(k)%d)
    return ks
E={v:eig(v) for v in obs}
def solve(restrict):
    dom={v:(E[v] if restrict else set(range(d))) for v in obs}
    order=sorted(obs,key=lambda v:-sum(v in c for c in C)); val={}
    def ok(): return all(sum(val[u] for u in c)%d==s for c,s in zip(C,S) if all(u in val for u in c))
    def bt(i):
        if i==len(order): return True
        for x in sorted(dom[order[i]]):
            val[order[i]]=x
            if ok() and bt(i+1): return True
            del val[order[i]]
        return False
    return bt(0)
print('Z_4 solution exists:',solve(False),'| solution with eigenvalues exists:',solve(True))
