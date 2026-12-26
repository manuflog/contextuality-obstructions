# every 5-line theta (grid minus a line): explicit small certificate? also: does each two-spread / grid contain a minimal family; line-orbit sizes under Sp(4,2)
import json,itertools
L=[tuple(map(tuple,l)) for l in json.load(open('L.json'))]; f=[r[1]=='1' for r in open('res.txt')]; b=[r[0]=='1' for r in open('res.txt')]
sp=lambda u,v:(u[0]*v[1]-u[1]*v[0]+u[2]*v[3]-u[3]*v[2])%2
V=[p for p in itertools.product((0,1),repeat=4) if any(p)]; add=lambda u,v:tuple((a+c)%2 for a,c in zip(u,v)); ix={frozenset(l):i for i,l in enumerate(L)}
G=set()
for a in V:
  for c in V:
    if sp(a,c)!=1: continue
    for e in V:
      if sp(a,e) or sp(c,e): continue
      for g in V:
        if sp(a,g) or sp(c,g) or sp(e,g)!=1: continue
        im=lambda v:tuple(sum(k*w[i] for k,w in zip(v,(a,c,e,g)))%2 for i in range(4))
        G.add(tuple(ix[frozenset(map(im,l))] for l in L))
print('group',len(G)); ap=lambda g,k:sum(1<<g[i] for i in range(15) if k>>i&1)
print('fiber verdict invariant under Sp(4,2):',all(f[ap(g,k)]==f[k] for g in G for k in range(1,1<<15,7)))
mg=[k for k in range(1<<15) if f[k] and not any(f[k&~(1<<i)] for i in range(15) if k>>i&1)]
seen=set();o=[]
for k in mg:
    if k in seen: continue
    O={ap(g,k) for g in G}; seen|=O; o.append((bin(k).count('1'),len(O)))
print('orbits of minimal families',o,'all fiber-contextual F:',sum(f))
