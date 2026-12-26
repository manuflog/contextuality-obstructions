from flint import *
from itertools import combinations
M19=[[42,1,-2,1],[1,27,-1,-1],[-2,-1,42,-1],[1,-1,-1,47]];M15=[[36,0,-1,-1],[0,21,-1,0],[-1,-1,38,2],[-1,0,2,21]]
g19=fmpz_mat([[0,0,1,0],[0,-1,0,0],[1,0,0,0],[0,0,0,-1]]);g15=fmpz_mat([[-1,0,-1,0],[0,-1,0,-1],[-1,0,1,0],[0,-1,0,1]])
for M,g in((M19,g19),(M15,g15)):
    M=fmpz_mat(M);print('commutes',M*g==g*M,'g^2',(g*g).tolist())
u=fmpz_mat([[1],[0],[1],[0]]);print('core19 eigenvector of 40: g u =',(g19*u).tolist())
# test of the field statement on random quartics: quadratic subfield (resolvent has a root) <=> x^4 field poly factors suitably; brute check via M companion, solving g^2=c numerically is replaced by the resolvent criterion and factor types
import random
random.seed(2);bad=0;seen={}
def types(f):
    D=f.discriminant();s=set()
    for p in range(3,1500):
        if fmpz(p).is_prime() and D%p:s.add(tuple(sorted(h.degree() for h,_ in nmod_poly([int(c) for c in f.coeffs()],p).factor()[1])))
    return s
for _ in range(1500):
    if random.random()<.5:
        a,b,c,d,D=[random.randint(-4,4) for _ in range(4)]+[random.choice([-3,-2,-1,2,3,5])]
        # norm of x^2+(a+b sqrtD)x+(c+d sqrtD): contains Q(sqrt D)
        f=fmpz_poly([c*c-D*d*d,2*a*c-2*D*b*d,a*a+2*c-D*b*b,2*a,1]);sub=True
    else:f=fmpz_poly([random.randint(-9,9) for _ in range(4)]+[1]);sub=None
    if len(f.factor()[1])!=1 or f.factor()[1][0][1]>1 or f.degree()!=4:continue
    has3=(1,3) in types(f)
    if sub and has3:bad+=1
    if sub is None:seen[has3]=seen.get(has3,0)+1
print('quartics with a quadratic subfield showing a 3-cycle:',bad,'; random quartics with 3-cycle',seen)
# W3 exact
R=[(0,0,0,1),(0,0,1,1),(0,1,1,0),(1,-1,-1,-1),(1,-1,-1,1),(1,-1,0,0),(1,-1,1,-1),(1,-1,1,1),(1,0,0,-1),(1,0,0,0),(1,0,0,1),(1,0,1,0),(1,1,1,-1),(1,1,1,1)]
n,d=14,4;dot=lambda a,b:sum(x*y for x,y in zip(a,b));E=[(i,j) for i,j in combinations(range(n),2) if dot(R[i],R[j])==0]
def mat(s,norm):
    J=[]
    for i,j in E:
        r=[0]*(n*d)
        for k in range(d):r[d*i+k]=R[j][k];r[d*j+k]=s*R[i][k]
        J.append(r)
    if norm:
        for i in range(n):
            r=[0]*(n*d)
            for k in range(d):r[d*i+k]=R[i][k]
            J.append(r)
    return fmpz_mat(J)
def null(M):
    X,r=M.nullspace();L=X.transpose().tolist();return [[int(a) for a in q] for q in L[:r]]
A,Bm=mat(1,True),mat(-1,False);X=null(A);Y=null(Bm);K=null(Bm.transpose());SA=null(mat(1,False).transpose())
print('pairs',len(E),'real kernel',len(X),'flexR',len(X)-6,'skew kernel',len(Y),'flex skew',len(Y)-(n+9),'stresses real,skew',len(SA),len(K))
# conj(z_i).z_j imaginary part: linear part v_i.z_j - z_i.v_j ; B has +v_j at i, -v_i at j  => sign -1 overall
k=K[0]
beta=fmpz_mat([[sum(k[e]*(dot(x[4*i:4*i+4],y[4*j:4*j+4])-dot(y[4*i:4*i+4],x[4*j:4*j+4])) for e,(i,j) in enumerate(E)) for y in Y] for x in X]);print('rank beta',beta.rank())
