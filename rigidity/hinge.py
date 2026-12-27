# hinge: K in C^n critical, n<d<2n, s=d-n. Rays: (K rotated by generic U, on coords 1..n), (K rotated by generic U', on coords s+1..d),
# a basis of <e_1..e_s>, a basis of <e_{n+1}..e_d>.  Generic unitary = independent GL_n element over F_p with formal conjugate the inverse.
from ds import *
import sys
def gl(n):
    M=[[random.randrange(p) for _ in range(n)] for _ in range(n)];A=nmod_mat(n,n,[x for r in M for x in r],p).inv()
    return M,[[int(A[i,j]) for j in range(n)] for i in range(n)]
def rot(K):
    n=len(K[0][0]);M,A=gl(n)
    return [([sum(M[i][k]*v[k] for k in range(n))%p for i in range(n)],[sum(c[k]*A[k][i] for k in range(n))%p for i in range(n)]) for v,c in K]
def pad(K,a,b): return [([0]*a+v+[0]*b,[0]*a+c+[0]*b) for v,c in K]
def hinge(K,d):
    n=len(K[0][0]);s=d-n;I=real([[int(i==j) for j in range(s)] for i in range(s)])
    return pad(rot(K),0,s)+pad(rot(K),s,0)+pad(I,0,n)+pad(I,n,0)
def ref(K,r): # K tensor C^r, each block refined by a generic basis
    out=[]
    for v,c in K:
        for x,y in rot(real([[int(i==j) for j in range(r)] for i in range(r)])):
            out.append(([a*b%p for a in v for b in x],[a*b%p for a in c for b in y]))
    return out
if __name__=="__main__":
    C=real(ck());E=real(c18())
    for nm,K,d in (('CK31',C,4),('Peres',peres(),4),('C18',E,5),('C18',E,6),('C18',E,7)):
        n=len(K[0][0]);info(f'hinge {nm} predicted d^2-5 formula(s=1) {d*d-5}',hinge(K,d))
    info('C18 x C2',ref(E,2));info('CK31 x C2',ref(C,2))
