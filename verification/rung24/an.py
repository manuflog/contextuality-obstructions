import json,itertools,collections,networkx as nx
L=[tuple(map(tuple,l)) for l in json.load(open('L.json'))]; R=[l.strip() for l in open('res.txt')]
S0=[int(open('ctx.txt').read().split()[4*i+3]) for i in range(15)]
b=[r[0]=='1' for r in R]; f=[r[1]=='1' for r in R]; N=1<<15; bits=lambda k:[i for i in range(15) if k>>i&1]
def inc(k):
    G=nx.Graph()
    for i in bits(k):
        for p in L[i]: G.add_edge(('L',i),('P',p))
    return G
def minimal(t): return [k for k in range(N) if t[k] and not any(t[k&~(1<<i)] for i in bits(k))]
mb=minimal(b); print('minimal contextual bases by lines',collections.Counter(len(bits(k)) for k in mb))
grids=[k for k in mb if len(bits(k))==6]; ts=[k for k in mb if len(bits(k))!=6]
for k in ts[:1]:
    c=collections.Counter(p for i in bits(k) for p in L[i]); H=nx.Graph([(i,j) for i in bits(k) for j in bits(k) if i<j and set(L[i])&set(L[j])])
    print('non-grid: points',len(c),'each on',set(c.values()),'negative lines',sum(S0[i] for i in bits(k)),'context graph is Petersen',nx.is_isomorphic(H,nx.petersen_graph()),'complement a spread',len({p for i in range(15) if not k>>i&1 for p in L[i]})==15)
print('contextual without a grid',sum(1 for k in range(N) if b[k] and not any(g&k==g for g in grids)), collections.Counter(len(bits(k)) for k in range(N) if b[k] and not any(g&k==g for g in grids)))
non=[k for k in range(1,N) if not b[k]]; gen=[k for k in non if f[k]]; har=[k for k in non if not f[k]]
print('noncontextual',len(non),'generative',len(gen),'harmless',len(har),'contextual with harmless fiber',sum(1 for k in range(N) if b[k] and not f[k]))
for n in range(1,16): print(n,'lines: noncontextual',sum(1 for k in non if len(bits(k))==n),'generative',sum(1 for k in gen if len(bits(k))==n),end=' | ')
print()
mg=[k for k in non if f[k] and not any(f[k&~(1<<i)] for i in bits(k))]; allmin=minimal(f)
print('minimal contextual-fiber families (all bases)',len(allmin),'noncontextual ones',len(mg))
hs=set(har); mx=[k for k in har if not any((k|1<<i) in hs for i in range(15) if not k>>i&1)]; print('maximal harmless',len(mx),collections.Counter(len(bits(k)) for k in mx))
D=json.load(open('minimal_generative.json'))
key=lambda l:frozenset(tuple(p) for p in l); im={key(l):i for i,l in enumerate(L)}; mp=[im[key(l)] for l in D['lines']]
print('minimal lists identical',{sum(1<<mp[i] for i in F) for F in D['minimal_generative']}==set(mg))
def core(G):
    G=G.copy()
    while True:
        r=[v for v in G if G.degree(v)<2]
        if not r: return G
        G.remove_nodes_from(r)
cyc=lambda G:G.number_of_edges()-G.number_of_nodes()+nx.number_connected_components(G)
def typ(k):
    G=core(inc(k)); hub=[v for v in G if G.degree(v)>=3]; 
    if cyc(G)!=2: return ('cyc',cyc(G))
    H=G.copy(); H.remove_nodes_from(hub)
    paths=sorted(sum(v[0]=='L' for v in c) for c in nx.connected_components(H))
    return (''.join(sorted(v[0] for v in hub)),tuple(paths),'direct edge' if len(hub)==2 and G.has_edge(*hub) else '')
print('minimal types',collections.Counter((len(bits(k)),len({p for i in bits(k) for p in L[i]}),cyc(inc(k)),typ(k)) for k in mg))
grid1=sum(1 for k in mg if len(bits(k))==5 and any(k&g==k for g in grids)); print('grid minus line',grid1)
c2=collections.defaultdict(collections.Counter)
for k in non:
    G=inc(k)
    if cyc(G)==2 and all(len(core(G).subgraph([v]))==0 or True for v in [0]): c2[typ(k)][f[k]]+=1
print('cyclomatic 2 types',{t:dict(c) for t,c in c2.items()})
print('cyclomatic number of harmless',collections.Counter(cyc(inc(k)) for k in har)); print('of generative',collections.Counter(cyc(inc(k)) for k in gen))
gp=[{p for i in bits(g) for p in L[i]} for g in grids]; cov={k:any(q<={p for i in bits(k) for p in L[i]} for q in gp) for k in non}
print('covers a square, harmless',sum(cov[k] and not f[k] for k in non),'; generative, covers none',sum((not cov[k]) and f[k] for k in non))
print('largest harmless',max(len(bits(k)) for k in har))
