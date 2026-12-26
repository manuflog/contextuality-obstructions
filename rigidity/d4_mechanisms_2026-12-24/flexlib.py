# flex(R): Hermitian flex of a ray list (extracted from the referee helper t2.py)
import numpy as np, itertools
from fractions import Fraction as F
def flex(R):
    R=np.array(R,complex);n,d=R.shape;R/=np.linalg.norm(R,axis=1)[:,None]
    Gm=np.abs(R.conj()@R.T);E=[(i,j) for i in range(n) for j in range(i) if Gm[i,j]<1e-9]
    # normal matrix J^T J, tangent vectors complex w_i perpendicular: use all 2dn reals
    N=2*d*n;A=np.zeros((N,N))
    def add(rows):
        idx=[a for a,_ in rows];v=np.array([b for _,b in rows]);A[np.ix_(idx,idx)]+=np.outer(v,v)
    for i,j in E:
        # <wi,vj>+<vi,wj> ; w=a+ib
        re=[];im=[]
        for c in range(d):
            vj=R[j,c];vi=R[i,c].conjugate()
            re+=[(2*(i*d+c),vj.real),(2*(i*d+c)+1,vj.imag),(2*(j*d+c),vi.real),(2*(j*d+c)+1,-vi.imag)]
            im+=[(2*(i*d+c),vj.imag),(2*(i*d+c)+1,-vj.real),(2*(j*d+c),vi.imag),(2*(j*d+c)+1,vi.real)]
        add(re);add(im)
    for i in range(n): add([(2*(i*d+c)+k,(R[i,c].real,R[i,c].imag)[k]) for c in range(d) for k in(0,1)])
    w=np.linalg.eigvalsh(A);z=int((w<1e-9).sum());return len(E),z-(n+d*d-1),w[z]
