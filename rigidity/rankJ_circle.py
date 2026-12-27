import sys; import os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, peres_penrose as pp
from itertools import combinations
S2=np.sqrt(2.0)
fam=pp.SLICE; V=len(fam); d=3; n=2*d*V
def qf(c): return c[0]+c[1]*S2
# each entry: list of (exponent e, real coeff m)
ent=[[[(k[0],qf(c)) for k,c in comp.items()] for comp in ray] for ray in fam]
def rays(th, deriv=False):
    R=np.zeros((V,d),complex)
    for i in range(V):
        for c in range(d):
            R[i,c]=sum(m*(1j*e if deriv else 1)*np.exp(1j*e*th) for e,m in ent[i][c])
    return R
R0=rays(0.3)
E=[(i,j) for i,j in combinations(range(V),2) if abs(np.vdot(R0[i],R0[j]))<1e-12]
# sanity: orthogonality identical in theta
for th in np.linspace(0,6.2,7):
    Rt=rays(th); assert all(abs(np.vdot(Rt[i],Rt[j]))<1e-12 for i,j in E)
print('edges',len(E))
def idx(i,c,im): return 2*d*i+2*c+im
def J(th):
    Rt=rays(th); P,Q=Rt.real,Rt.imag; rows=[]
    for i,j in E:
        re=np.zeros(n); im=np.zeros(n)
        for c in range(d):
            re[idx(i,c,0)]+=P[j,c]; re[idx(i,c,1)]+=Q[j,c]; re[idx(j,c,0)]+=P[i,c]; re[idx(j,c,1)]+=Q[i,c]
            im[idx(i,c,0)]+=Q[j,c]; im[idx(i,c,1)]-=P[j,c]; im[idx(j,c,0)]-=Q[i,c]; im[idx(j,c,1)]+=P[i,c]
        rows+= [re,im]
    for i in range(V):
        r=np.zeros(n)
        for c in range(d): r[idx(i,c,0)]=P[i,c]; r[idx(i,c,1)]=Q[i,c]
        rows.append(r)
    return np.array(rows)
def W(th):
    Rt=rays(th); P,Q=Rt.real,Rt.imag; Dt=rays(th,True); vs=[]
    for i in range(1,V):   # drop vertex 0 phase (global relation)
        t=np.zeros(n)
        for c in range(d): t[idx(i,c,0)]=-Q[i,c]; t[idx(i,c,1)]=P[i,c]
        vs.append(t)
    for a in range(d):
        t=np.zeros(n)
        for i in range(V): t[idx(i,a,0)]=-Q[i,a]; t[idx(i,a,1)]=P[i,a]
        vs.append(t)
    for a in range(d):
        for b in range(a+1,d):
            t=np.zeros(n); s=np.zeros(n)
            for i in range(V):
                t[idx(i,a,0)]+=P[i,b]; t[idx(i,a,1)]+=Q[i,b]; t[idx(i,b,0)]-=P[i,a]; t[idx(i,b,1)]-=Q[i,a]
                s[idx(i,a,0)]-=Q[i,b]; s[idx(i,a,1)]+=P[i,b]; s[idx(i,b,0)]-=Q[i,a]; s[idx(i,b,1)]+=P[i,a]
            vs+=[t,s]
    w=np.zeros(n)
    for i in range(V):
        for c in range(d): w[idx(i,c,0)]=Dt[i,c].real; w[idx(i,c,1)]=Dt[i,c].imag
    vs.append(w)
    return np.array(vs)
# decompose M(th)=A+B cos+C sin exactly (entries have |e|<=1)
def ABC(F):
    F0,Fp,Fh=F(0.0),F(np.pi),F(np.pi/2)
    A=(F0+Fp)/2; B=(F0-Fp)/2; C=Fh-A
    th=0.77; assert np.max(np.abs(F(th)-(A+B*np.cos(th)+C*np.sin(th))))<1e-12
    return A,B,C
for name,F,k in [('J',J,156),('W (41 trivial + tangent)',W,42)]:
    A,B,C=ABC(F)
    L=np.linalg.norm(B,2)+np.linalg.norm(C,2)
    N=20000; ths=np.linspace(0,2*np.pi,N+1); h=ths[1]-ths[0]
    smin=np.inf; maxnorm=0
    for th in ths:
        M=F(th); s=np.linalg.svd(M,compute_uv=False); smin=min(smin,s[k-1]); maxnorm=max(maxnorm,s[0])
        if name=='J': assert s[k]<1e-9 if k<len(s) else True
    rnd=1e-12*maxnorm*max(M.shape)
    print(f'{name}: shape {M.shape}, min sigma_{k} on grid = {smin:.6g}, Lipschitz L <= {L:.4g}, h/2*L = {L*h/2:.3g}, rounding margin {rnd:.2g}, certified lower bound = {smin-L*h/2-rnd:.6g}')
