#!/usr/bin/env python3
"""Flagship Prop secondorder (3) holds only for pure flexes: 14 rays of Peres-24 with stress-free real
block; pure real and pure imaginary flexes pass the second-order test, generic mixed flexes fail (NUMERICAL)."""
import numpy as np
R=np.array([(0,0,0,1),(0,0,1,1),(0,1,1,0),(1,-1,-1,-1),(1,-1,-1,1),(1,-1,0,0),(1,-1,1,-1),(1,-1,1,1),(1,0,0,-1),(1,0,0,0),(1,0,0,1),(1,0,1,0),(1,1,1,-1),(1,1,1,1)],float)
n,d=R.shape; E=[(i,j) for i in range(n) for j in range(i+1,n) if abs(R[i]@R[j])<1e-12]; print('pairs',len(E))
# complex unknowns z_i = a_i + i b_i ; real vector [a (nd), b (nd)]
def J():
    M=np.zeros((2*len(E),2*n*d))
    for r,(i,j) in enumerate(E):
        # Re: v_i.a_j + v_j.a_i ; Im: v_i.b_j - v_j.b_i   (from <v_i+z_i, v_j+z_j>, conj on first)
        M[2*r,d*j:d*j+d]=R[i]; M[2*r,d*i:d*i+d]=R[j]
        M[2*r+1,n*d+d*j:n*d+d*j+d]=R[i]; M[2*r+1,n*d+d*i:n*d+d*i+d]=-R[j]
    return M
M=J(); U,s,Vt=np.linalg.svd(M); rk=(s>1e-9).sum(); K=Vt[rk:]; print('rank',rk,'kernel',len(K))
def Q(w):
    a=w[:n*d].reshape(n,d); b=w[n*d:].reshape(n,d); out=[]
    for i,j in E:
        z=(a[i]-1j*b[i])@(a[j]+1j*b[j]); out+= [z.real, z.imag]
    return np.array(out)
cok=U[:,rk:]  # stresses
rng=np.random.default_rng(1)
def resid(w): return np.linalg.norm(cok.T@Q(w))/max(1e-30,np.linalg.norm(w)**2)
# pure real / pure imag flexes: project kernel onto a-part-only / b-part-only subspaces
Ka=K[:, :n*d]; Kb=K[:, n*d:]
# real-only kernel vectors: solve for combos with b=0
_,sb,vb=np.linalg.svd(Kb.T); real_only=(vb[(sb>1e-9).sum():]@K) if (sb>1e-9).sum()<len(K) else np.zeros((0,2*n*d))
_,sa,va=np.linalg.svd(Ka.T); imag_only=(va[(sa>1e-9).sum():]@K)
print('real-only dim',len(real_only),'imag-only dim',len(imag_only))
print('pure real resid',max(resid(rng.standard_normal(len(real_only))@real_only) for _ in range(5)))
print('pure imag resid',max(resid(rng.standard_normal(len(imag_only))@imag_only) for _ in range(5)))
print('mixed resid',[round(resid(rng.standard_normal(len(K))@K),5) for _ in range(5)])
