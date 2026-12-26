# Exact counterexample to "rank A >= rank B" and to flex_R - flex_skew <= d-1 (flagship, prop:hermbilinear). d = 3, ten integer rays.
import sympy as sp, itertools
R=[(0,1,0),(0,1,1),(0,2,-1),(1,0,0),(1,0,1),(1,1,-1),(1,1,2),(1,-2,2),(2,0,-1),(2,-1,-2)]
n=len(R);d=3;dot=lambda a,b:sum(x*y for x,y in zip(a,b))
assert all(sp.Matrix([R[i],R[j]]).rank()==2 for i in range(n) for j in range(i))
E=[(i,j) for i in range(n) for j in range(i) if dot(R[i],R[j])==0]
def row(i,j,s):
    r=[0]*(n*d)
    for c in range(d): r[i*d+c]=R[j][c]; r[j*d+c]=s*R[i][c]
    return r
A=sp.Matrix([row(i,j,1) for i,j in E]);B=sp.Matrix([row(i,j,-1) for i,j in E])
N=sp.Matrix([[R[i][c] if k==i else 0 for k in range(n) for c in range(d)] for i in range(n)])
deg=[sum(i in e for e in E) for i in range(n)]
print('edges',len(E),'degrees',deg,'triangles',[t for t in itertools.combinations(range(n),3) if all((max(a,b),min(a,b)) in E for a,b in itertools.combinations(t,2))])
print('rank A',A.rank(),'rank B',B.rank(),'rank A+N',A.col_join(N).rank())
# trivial spaces
def span(rows): return sp.Matrix(rows).rank()
so=[];sy=[]
for a in range(3):
    for b in range(a,3):
        M=sp.zeros(3);M[a,b]=M[b,a]=1;sy.append([x for v in R for x in M*sp.Matrix(v)])
        if a<b:
            M=sp.zeros(3);M[a,b]=1;M[b,a]=-1;so.append([x for v in R for x in M*sp.Matrix(v)])
ph=[[R[i][c] if k==i else 0 for k in range(n) for c in range(d)] for i in range(n)]
tr=span(so);ts=span(sy+ph);r=len(sy)+n-ts
fr=n*d-A.col_join(N).rank()-tr;fs=n*d-B.rank()-ts
print('trivial real',tr,'skew',ts,'r',r,'flex_R',fr,'flex_skew',fs,'difference',fr-fs,'bound d-1 =',d-1)
w=A.T.nullspace();print('stress',[(E[k],w[0][k]) for k in range(len(E))] if w else None)
import networkx as nx
G=nx.Graph(E);print('Petersen?',nx.is_isomorphic(G,nx.petersen_graph()),'girth',nx.girth(G),'chromatic bip',nx.is_bipartite(G),'aut',sum(1 for _ in nx.isomorphism.GraphMatcher(G,G).isomorphisms_iter()))
