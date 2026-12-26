# independent matrix check: F_4 on 16-dim, F_6 satisfied by two QUBITS (Theorem A), square at d=8 by qubits
import sys; sys.argv=['x']; exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'solution_group_check.py')).read().split("for d in range(2,130,2)")[0].replace('if "-ab" in sys.argv: sys.argv.remove("-ab")',''))
import cmath
def mul(A,B): return [[sum(a*b for a,b in zip(r,c)) for c in zip(*B)] for r in A]
def kron(A,B): return [[a*b for a in r for b in s] for r in A for s in B]
def W1(a,b,N):
    t=cmath.exp(1j*cmath.pi/N); M=[[0]*N for _ in range(N)]
    for j in range(N): M[(j+a)%N][j]=t**(a*b)*t**(2*b*j)
    return M
def W(v,N): return kron(W1(v[0],v[1],N),W1(v[2],v[3],N))
def test(d,N):
    L,C=fam(d); sg=signs(d); O={n:W(v,N) for n,v in L.items()}; m=0
    for c,s in zip(C,sg):
        P=O[c[0]]
        for x in c[1:-1]: P=mul(P,O[x])
        m=max(m,max(abs(P[i][j]-(-1)**s*O[c[-1]][i][j]) for i in range(N*N) for j in range(N*N)))
        for x in set(c):
            for y in set(c):
                A,B=mul(O[x],O[y]),mul(O[y],O[x]); m=max(m,max(abs(A[i][j]-B[i][j]) for i in range(N*N) for j in range(N*N)))
    print("F_%d on two %d-level systems, max residual %.1e"%(d,N,m))
for d,N in((2,2),(4,4),(6,2),(10,2),(12,4),(6,6),(4,2)): test(d,N)
