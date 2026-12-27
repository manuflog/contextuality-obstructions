from lib16 import *
F=json.load(open(R+'fiber16_ctxs.json')); l=np.load(R+'cert16_lambda.npy'); nz=np.nonzero(l%16)[0]; C=[F[i] for i in nz]
V=sorted({tuple(v) for c in C for v in c}); W=json.load(open(sys.argv[2])); c=np.cos(np.pi/8)
for name,w in W.items():
  g=dict(zip(V,[int(x,16) for x in w]))
  for sg in (-1,1):
    dv=[(sum(g[tuple(v)] for v in q)-scal(q,16,sg))%16 for q in C]; h=Counter(dv)
    # numerical spectrum from explicit order/scalar formula
    bad=sum(g[v] not in spec(v,16,sg) for v in V if spec(v,16,sg) is not None); non=sum(spec(v,16,sg) is None for v in V)
    print(name,'lift',sg,len(C),len(V),dict(sorted(h.items())),'score',sum(np.cos(2*np.pi*x/16) for x in dv),'congruence',sum(int(l[i])*x for i,x in zip(nz,dv))%16,'spectral violations',bad,'half-integer spectra',non)
print(335+28*c,322+39*c+2*c*c,357+6*c)
