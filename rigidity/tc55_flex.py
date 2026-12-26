import numpy as np, itertools
from flex import flex, graph
w=np.exp(2j*np.pi/3); nu=np.exp(1j*np.pi/3); nb=nu.conjugate(); w2=w*w
be=-2+1j*np.sqrt(3); ga=(5+1j*np.sqrt(3))/2
R={2:(1,0,-1),3:(1,-1,0),4:(w,0,-1),5:(1,-w2,0),6:(w2,0,-1),7:(1,-w,0),8:(0,1,-w2),9:(0,1,-w),
10:(1,1,1),11:(1,w,w2),12:(1,w2,w),13:(1,w2,w2),14:(w2,w2,1),15:(w2,1,w2),16:(1,w,w),17:(w,w,1),18:(w,1,w),
20:(0,1,0),21:(0,0,1),22:(1,2*nb,w2),23:(1,w2,2*nb),24:(1,2*nu,w),25:(1,w,2*nu),26:(2,nu,nb),27:(2,nb,nu),
28:(1,2*nb,1),29:(1,1,2*nb),30:(1,-2,w),31:(1,w,-2),32:(2,nb,-1),33:(2,-1,nb),34:(1,2*nu,1),35:(1,1,2*nu),
36:(1,-2,w2),37:(1,w2,-2),38:(2,-1,nu),39:(2,nu,-1),40:(1,0,1),41:(1,1,0),42:(1,0,w2),43:(1,w2,0),44:(1,0,w),45:(1,w,0),
46:(-1,2,2),47:(2,2,-1),48:(2,-1,2),61:(be.conjugate(),1,1),62:(1,ga.conjugate(),w2),63:(1,w2,ga.conjugate()),
64:(nu,2,2),65:(2,2*w,nb),66:(2,nb,2*w),73:(-1,1,1),74:(1,nu,nb),75:(1,nb,nu)}
keys=sorted(R); V=np.array([R[k] for k in keys],complex); V/=np.linalg.norm(V,axis=1)[:,None]
E=graph(V); n=len(V); print('rays',n,'edges',len(E))
adj={i:set() for i in range(n)}
for i,j in E: adj[i].add(j); adj[j].add(i)
tri=[t for t in itertools.combinations(range(n),3) if t[1] in adj[t[0]] and t[2] in adj[t[0]] and t[2] in adj[t[1]]]
print('triads',len(tri),'degrees',sorted(len(adj[i]) for i in range(n)))
from pysat.solvers import Cadical153
def colorable(keep):
    s=Cadical153(); keep=set(keep)
    for i,j in E:
        if i in keep and j in keep: s.add_clause([-(i+1),-(j+1)])
    for t in tri:
        if all(x in keep for x in t): s.add_clause([x+1 for x in t])
    return s.solve()
print('colorable',colorable(range(n)))
print('critical',all(colorable([k for k in range(n) if k!=i]) for i in range(n)))
print('flex (flex,rank,ker,triv)',flex(V,E))
# gap check
import flex as F
Vc=V
rows=[]
d=3
def var(i,vec):
    r=np.zeros(2*n*d); r[2*i*d:2*i*d+d]=vec.real; r[2*i*d+d:2*i*d+2*d]=vec.imag; return r
for i,j in E:
    rows.append(var(i,V[j])+var(j,V[i]))
    r=np.zeros(2*n*d)
    r[2*i*d:2*i*d+d]+=V[j].imag; r[2*i*d+d:2*i*d+2*d]+=-V[j].real
    r[2*j*d:2*j*d+d]+=-V[i].imag; r[2*j*d+d:2*j*d+2*d]+=V[i].real
    rows.append(r)
for i in range(n): rows.append(var(i,V[i]))
sv=np.linalg.svd(np.array(rows),compute_uv=False)
print('singular values around the gap',sv[262:270])
# conjugate realization: is it unitarily equivalent as a labelled set? compare a triple invariant
G=V@V.conj().T
bad=0
for a,b,c in itertools.combinations(range(n),3):
    t=G[a,b]*G[b,c]*G[c,a]
    if abs(t.imag)>1e-9: bad+=1
print('triples with non-real Bargmann invariant',bad)
