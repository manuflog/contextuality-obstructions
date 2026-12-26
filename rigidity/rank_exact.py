import sys,math,time; import os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, flint
exec(open(os.path.join(HERE,'rankJ_circle.py')).read().split('# decompose')[0].replace("print('edges',len(E))",""))
# exact entries: (1+t^2)*J as integer polys in t with sqrt2 parts.
# ray coord (i,c): list of (e,m=(a,b)); P=(1+t^2)Re, Q=(1+t^2)Im
def coordpoly(i,c):
    P={};Qp={}  # dict part(0/1) -> poly coeff list [t^0,t^1,t^2]
    for k,mc in fam[i][c].items():
        e=k[0]; a,b=int(mc[0]),int(mc[1])
        for part,val in ((0,a),(1,b)):
            if e==0: pp=[val,0,val]; qq=[0,0,0]
            else: pp=[val,0,-val]; qq=[0,2*e*val,0]
            P[part]=[x+y for x,y in zip(P.get(part,[0,0,0]),pp)]; Qp[part]=[x+y for x,y in zip(Qp.get(part,[0,0,0]),qq)]
    z=[0,0,0]; return [P.get(0,z),P.get(1,z)],[Qp.get(0,z),Qp.get(1,z)]
CP=[[coordpoly(i,c) for c in range(d)] for i in range(V)]
def Jpoly():
    # rows of polynomials: each entry [part0 coeffs, part1 coeffs]
    zero=lambda:[[0,0,0],[0,0,0]]
    def addto(e,src,sgn=1):
        for p in range(2):
            for k in range(3): e[p][k]+=sgn*src[p][k]
    rows=[]
    for i,j in E:
        re=[zero() for _ in range(n)]; im=[zero() for _ in range(n)]
        for c in range(d):
            Pi,Qi=CP[i][c]; Pj,Qj=CP[j][c]
            addto(re[idx(i,c,0)],Pj); addto(re[idx(i,c,1)],Qj); addto(re[idx(j,c,0)],Pi); addto(re[idx(j,c,1)],Qi)
            addto(im[idx(i,c,0)],Qj); addto(im[idx(i,c,1)],Pj,-1); addto(im[idx(j,c,0)],Qi,-1); addto(im[idx(j,c,1)],Pi)
        rows+=[re,im]
    for i in range(V):
        r=[zero() for _ in range(n)]
        for c in range(d): Pi,Qi=CP[i][c]; addto(r[idx(i,c,0)],Pi); addto(r[idx(i,c,1)],Qi)
        rows.append(r)
    return rows
JP=Jpoly()
# sanity vs float J at t=0.37
tt=0.37; th=2*math.atan(tt)
Jf=np.array([[ (sum(e[0][k]*tt**k for k in range(3))+math.sqrt(2)*sum(e[1][k]*tt**k for k in range(3)))/(1+tt*tt) for e in row] for row in JP])
assert np.max(np.abs(Jf-J(th)))<1e-12, np.max(np.abs(Jf-J(th)))
# choose 156 rows/cols by pivoted QR at a generic point
import numpy.linalg as la
def pivots(M,k):
    M=M.copy(); piv=[]
    A=M.copy()
    for _ in range(k):
        nrm=np.linalg.norm(A,axis=0); j=int(np.argmax(nrm)); piv.append(j)
        q=A[:,j]/nrm[j]; A=A-np.outer(q,q@A)
    return sorted(piv)
J0=J(1.1); cols=pivots(J0,156); rows=pivots(J0[:,cols].T.copy(),156)
print('minor smallest sv at several theta:',[round(float(la.svd(J(x)[np.ix_(rows,cols)],compute_uv=False)[-1]),4) for x in (0,0.5,1.1,2,3,np.pi-1e-3)])
sub=[[JP[r][c] for c in cols] for r in rows]; k=156; K=2*k
# coefficient bound: prod over columns of the 2k x 2k integer matrix of column l1 norms (in t-coeffs)
logb=0
for c in range(K):
    s=0
    for r in range(K):
        blk_r,blk_c=r//k,c//k; rr,cc=r%k,c%k; e=sub[rr][cc]
        coef = e[0] if blk_r==blk_c else (e[1] if blk_r==1 else [2*x for x in e[1]])
        s+=sum(abs(x) for x in coef)
    logb+=math.log2(max(s,1))
print('log2 coefficient bound',round(logb,1))
deg=2*K  # det degree <= 2*312
def det_mod(p,tv):
    M=[]
    for r in range(K):
        row=[]
        for c in range(K):
            blk_r,blk_c=r//k,c//k; e=sub[r%k][c%k]
            coef = e[0] if blk_r==blk_c else (e[1] if blk_r==1 else [2*x for x in e[1]])
            row.append((coef[0]+coef[1]*tv+coef[2]*tv*tv)%p)
        M.append(row)
    return int(flint.nmod_mat(M,p).det())
def interp(xs,ys,p):
    # Newton then expand
    n_=len(xs); c=list(ys)
    for j in range(1,n_):
        for i in range(n_-1,j-1,-1):
            c[i]=(c[i]-c[i-1])*pow(xs[i]-xs[i-j],-1,p)%p
    poly=[0]*n_; poly[0]=c[-1]
    cur=[c[-1]]
    for i in range(n_-2,-1,-1):
        # cur = cur*(x-xs[i]) + c[i]
        new=[0]*(len(cur)+1)
        for a,v in enumerate(cur): new[a+1]=(new[a+1]+v)%p; new[a]=(new[a]-v*xs[i])%p
        new[0]=(new[0]+c[i])%p; cur=new
    return cur
from sympy import nextprime
p=2**61; mods=[];res=[]; Mprod=1; t0=time.time()
while math.log2(Mprod)<logb+2:
    p=nextprime(p); xs=list(range(1,deg+2)); ys=[det_mod(p,x) for x in xs]
    res.append(interp(xs,ys,p)); mods.append(p); Mprod*=p
    print('prime',len(mods),'time',round(time.time()-t0)); sys.stdout.flush()
# CRT
coeffs=[]
for a in range(deg+1):
    x=0;Mx=1
    for r,m in zip(res,mods):
        v=r[a] if a<len(r) else 0
        # combine
        inv=pow(Mx,-1,m); x=x+Mx*((v-x)*inv%m); Mx*=m
    if x>Mx//2: x-=Mx
    coeffs.append(x)
N=flint.fmpz_poly(coeffs)
print('deg N',N.degree(),'nonzero',N!=0)
open(('NpolyW.txt' if K==84 else 'Npoly.txt'),'w').write(str(coeffs))
g=N.gcd(N.derivative()); print('squarefree part degree', (N/ g).degree() if g.degree()>0 else N.degree())


