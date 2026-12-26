import itertools,sympy as sp
S="0001 0010 0011 0100 0101 010- 0110 1000 1001 100- 1010 1100 111- 11-1 11-- 1-00 1-1- 1--1 1---".split()
V=[sp.Matrix([{'0':0,'1':1,'-':-1}[c] for c in w]) for w in S]
g=lambda a,b:sp.simplify((a.H*b)[0])==0
E=[(i,j) for i in range(19) for j in range(i) if g(V[i],V[j])]
A={i:{j for j in range(19) if (i,j) in E or (j,i) in E} for i in range(19)}
B=[c for c in itertools.combinations(range(19),4) if all(b in A[a] for a,b in itertools.combinations(c,2))]
print('19 rays pairs',len(E),'full bases',len(B),[[S[i] for i in b] for b in B])
# plane of the pair: orthogonal to neighbours
u=sp.Matrix([1,2,-2,1]);  # x=2 : (1,x,-x,1),(x,-1,1,x)
v=sp.Matrix([2,-1,1,2]);print('u.v',(u.T*v)[0])
nb=[i for i in range(19) if g(V[i],u) and g(V[i],v)];print('neighbours',[S[i] for i in nb], 'only u',[S[i] for i in range(19) if g(V[i],u) and i not in nb],[S[i] for i in range(19) if g(V[i],v) and i not in nb])
ch=[c for c in itertools.combinations(nb,2) if g(V[c[0]],V[c[1]])];print('completing pairs',[[S[i] for i in c] for c in ch])
allB=[list(b) for b in B]+[list(c)+[19,20] for c in ch]
print('bases',len(allB),'incidence',[sum(k in b for b in allB) for k in range(21)])
# exact flex over Q(i): pair (u',v') Gaussian generic in the plane
def flex(R):
    n=len(R);d=4;rows=[]
    for i in range(n):
        for j in range(i):
            if sp.expand((R[i].H*R[j])[0])==0:
                # <w_i,R_j>+<R_i,w_j>=0 ; w=a+ib
                re=[0]*(8*n);im=[0]*(8*n)
                for c in range(4):
                    p,q=R[j][c].as_real_imag();re[8*i+2*c]+=p;re[8*i+2*c+1]+=q;im[8*i+2*c]+=q;im[8*i+2*c+1]-=p
                    p,q=R[i][c].as_real_imag();re[8*j+2*c]+=p;re[8*j+2*c+1]+=q;im[8*j+2*c]-=q;im[8*j+2*c+1]+=p
                rows+=[re,im]
    from sympy.polys.matrices import DomainMatrix as D
    rk=D.from_Matrix(sp.Matrix(rows)).convert_to(sp.QQ).rank()
    T=[]
    for i in range(n):
        for z in (1,sp.I):
            r=[0]*(8*n)
            for c in range(4):
                p,q=sp.expand(z*R[i][c]).as_real_imag();r[8*i+2*c]=p;r[8*i+2*c+1]=q
            T.append(r)
    for a in range(4):
        for b in range(4):
            H=sp.zeros(4,4)
            if a==b:H[a,a]=sp.I
            elif a<b:H[a,b]=1;H[b,a]=-1
            else:H[a,b]=sp.I;H[b,a]=sp.I
            r=[0]*(8*n)
            for i in range(n):
                w=H*R[i]
                for c in range(4):
                    p,q=sp.expand(w[c]).as_real_imag();r[8*i+2*c]=p;r[8*i+2*c+1]=q
            T.append(r)
    rt=D.from_Matrix(sp.Matrix(T)).convert_to(sp.QQ).rank()
    return len(rows)//2,8*n-rk-rt
print('flex 19',flex(V))
z=2+3*sp.I; up=(u*sp.conjugate(z)*0+sp.Matrix([1,2,-2,1])+z*sp.Matrix([2,-1,1,2]));vp=(-sp.conjugate(z)*sp.Matrix([1,2,-2,1])+sp.Matrix([2,-1,1,2]))
up=up.applyfunc(sp.expand);vp=vp.applyfunc(sp.expand)
print('pair orth',sp.expand((up.H*vp)[0]),'flex 21 at complex point',flex(V+[up,vp]),'at x=2',flex(V+[u,v]))
