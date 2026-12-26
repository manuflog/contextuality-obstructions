import sys,subprocess,itertools,re; sys.path.insert(0,'.')
import numpy as np
import branch_d4flex as b
g=b.stable_graph('M9',verbose=False)
rays=g['rays']; R=len(rays)
def parse(s):
    m={'0':(0,0),'1':(1,0),'-1':(-1,0),'X':(1,1),'-X':(-1,1)}; return m[s]
def canon(v):
    v=[(c,p) for c,p in v]
    k=next(i for i,(c,p) in enumerate(v) if c)
    c0,p0=v[k]
    return tuple((c*c0, p-p0) if c else (0,0) for c,p in v)
idx={canon([parse(s) for s in r]):i for i,r in enumerate(rays)}
assert len(idx)==R
base=[[parse(s) for s in r] for r in rays]
def act(perm,signs,conj):
    out=[]
    for v in base:
        w=[None]*4
        for i in range(4):
            c,p=v[i]; w[perm[i]]=(c*signs[i], -p if conj else p)
        out.append(idx.get(canon(w)))
    return tuple(out)
G=set()
for perm in itertools.permutations(range(4)):
  for signs in itertools.product([1,-1],repeat=4):
    for conj in (0,1):
      a=act(perm,signs,conj)
      if None not in a: G.add(a)
print('distinct ray permutations from signed perms x conj:',len(G))
# nauty group generators
pairs=[tuple(p) for p in g['pairs']]; bases=[tuple(x) for x in g['bases']]
n=R+len(bases); E={v:set() for v in range(n)}
for i,j in pairs: E[i].add(j)
for t,bs in enumerate(bases):
  for r in bs: E[R+t].add(r)
lines=[f'n={n} g']+[' '.join(map(str,sorted(E[v])))+(';' if v<n-1 else '.') for v in range(n)]
open('nauty_out.txt','w').write('');out=subprocess.run(['dreadnaut'],input='-m\n'+'\n'.join(lines)+f'\nf=[0:{R-1}|{R}:{n-1}]\nx\nq\n',capture_output=True,text=True).stdout
# parse cycle-notation generators
gens=[]
txt=out.split('\n')
cur=''
for line in txt:
    if line.strip().startswith('('): cur+=line
    elif cur: gens.append(cur); cur=''
    if 'level' in line and cur: gens.append(cur); cur=''
gl=[]
for gtxt in gens:
    p=list(range(n))
    for cyc in re.findall(r'\(([^)]*)\)',gtxt):
        e=list(map(int,cyc.split()))
        for a,bb in zip(e,e[1:]+e[:1]): p[a]=bb
    gl.append(tuple(p[:R]))
print('nauty generators parsed',len(gl))
inG=[gg in G for gg in gl]; print('generators inside signed-perm x conj group:',inG)
# geometric test of non-member generators at x=(3+4i)/5
x=(3+4j)/5
V=np.array([[c*x**p for c,p in v] for v in base]); V=V/np.linalg.norm(V,axis=1)[:,None]
Gm=V.conj()@V.T
rng=np.random.default_rng(1)
for k,gg in enumerate(gl):
    if gg in G: continue
    p=np.array(gg)
    mod=np.max(np.abs(np.abs(Gm)-np.abs(Gm[np.ix_(p,p)])))
    tri=[];
    for _ in range(2000):
        i,j,l=rng.choice(R,3,replace=False)
        B=Gm[i,j]*Gm[j,l]*Gm[l,i]; Bp=Gm[p[i],p[j]]*Gm[p[j],p[l]]*Gm[p[l],p[i]]
        if abs(B)>1e-9: tri.append((abs(B-Bp),abs(B-np.conj(Bp))))
    tri=np.array(tri)
    print('gen',k,'moduli diff',mod,' unitary-type max',tri[:,0].max(),' antiunitary-type max',tri[:,1].max())
