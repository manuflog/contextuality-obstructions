"""Independent check: a critical KS set in d=3 with sum P = (n/3) I and flexes that destroy the identity. Reads X (n x 3)."""
import sys,numpy as np,itertools
from mpmath import mp,mpf
from pysat.solvers import Glucose4
mp.dps=50
X=np.load(sys.argv[1]);n=len(X);g=abs(X@X.T);iu=[(i,j) for i in range(n) for j in range(i)]
E=[(i,j) for i,j in iu if g[i,j]<1e-10];rest=min(g[i,j] for i,j in iu if g[i,j]>=1e-10)
A=[set() for _ in range(n)]
for i,j in E:A[i].add(j);A[j].add(i)
T=[(i,j,k) for i,j in E for k in A[i]&A[j] if k<j]
print('rays',n,'pairs',len(E),'triads',len(T),'smallest other overlap',rest)
def colorable(S):   # fresh solver each time, only the rays of S
    s=Glucose4();S=set(S)
    for i,j in E:
        if i in S and j in S:s.add_clause([-(i+1),-(j+1)])
    for t in T:
        if S>=set(t):s.add_clause([v+1 for v in t])
    r=s.solve();s.delete();return r
print('uncolorable',not colorable(range(n)),'critical',all(colorable(set(range(n))-{v}) for v in range(n)))
tr=[(0,0),(1,1),(0,1),(0,2),(1,2)]      # with the norms these five give sum P = n/3 I
m=len(E)+n+5;D=np.zeros((m,3*n))
for r,(i,j) in enumerate(E):D[r,3*i:3*i+3]=X[j];D[r,3*j:3*j+3]=X[i]
for i in range(n):D[len(E)+i,3*i:3*i+3]=2*X[i]
for q,(a,b) in enumerate(tr):
    for i in range(n):D[len(E)+n+q,3*i+a]+=X[i,b];D[len(E)+n+q,3*i+b]+=X[i,a]
sv=np.linalg.svd(D)[1];print('Jacobian incl. sum P:',D.shape,'smallest singular value',sv.min(),'largest',sv.max())
R=np.linalg.pinv(D)
Y=[[mpf(float(c)) for c in v] for v in X]
def F(Y):
    f=[sum(a*b for a,b in zip(Y[i],Y[j])) for i,j in E]+[sum(a*a for a in v)-1 for v in Y]
    return f+[sum(v[a]*v[b] for v in Y)-(mpf(n)/3 if a==b else 0) for a,b in tr]
for it in range(5):
    f=F(Y);mx=max(abs(a) for a in f);print('  Newton residual',mp.nstr(mx,3))
    sc=mx if mx>0 else mpf(1);c=R@np.array([float(a/sc) for a in f])
    Y=[[Y[i][k]-mpf(float(c[3*i+k]))*sc for k in range(3)] for i in range(n)]
# Kantorovich: F quadratic; ||D(x)-D(y)|| <= L|x-y|, L<= 2*sqrt(max degree)+2+2*sqrt(n) (crude)
L=2*max(map(len,A))+2+2*n**.5;b=1/sv.min();print('Kantorovich h = beta^2 L |F| at the double-precision point:',b*b*L*np.linalg.norm([float(a) for a in F([[mpf(float(c)) for c in v] for v in X])]))
Dk=D[:len(E)+n];k=np.linalg.svd(Dk)[2][np.linalg.matrix_rank(Dk):];print('real flex',len(k)-3,'; independent first-order changes of sum P along flexes',np.linalg.matrix_rank(D[len(E)+n:]@k.T,1e-8))
one=np.zeros((len(T),n))
for r,t in enumerate(T):one[r,list(t)]=1
res=np.linalg.lstsq(one.T,np.ones(n),rcond=None);print('all-ones vector in span of triads:',np.linalg.norm(one.T@res[0]-1)<1e-9)
