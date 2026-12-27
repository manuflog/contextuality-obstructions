"""Paper B, Proposition "No fiber doubling law": two contextual families at d=4 with noncontextual fiber at d=8.
Reads the two JSON files next to this script, recomputes everything, needs no solver."""
import json, itertools, os
HERE=os.path.dirname(os.path.abspath(__file__))
def pair(u,v): return sum(u[i+1]*v[i]-u[i]*v[i+1] for i in (0,2))
def s(C,d):   # product of W^-(v) = omega^s
    E=-sum(v[0]*v[1]+v[2]*v[3] for v in C)+2*sum(C[j][i+1]*C[k][i] for i in (0,2) for k in range(3) for j in range(k))
    assert E%2==0; return (E%(2*d))//2
def ok(C,d): return all(sum(c)%d==0 for c in zip(*C)) and all(pair(a,b)%d==0 for a in C for b in C)
def check(name):
    print(name)
    J=json.load(open(os.path.join(HERE,name)))
    F=J['base']; assert all(ok(C,4) for C in F)
    cnt={}
    for i,C in enumerate(F):
        for v in C: cnt[tuple(v)]=cnt.get(tuple(v),0)+(1 if i<3 else -1)
    assert set(cnt.values())=={0} and len(cnt)==9
    val=(sum(s(C,4) for C in F[:3])-sum(s(C,4) for C in F[3:]))%4
    print('base certificate (+1 rows, -1 columns) value mod 4:',val); assert val==2
    g={tuple(k):v for k,v in J['assignment_mod8']}
    bits=list(itertools.product((0,1),repeat=4)); n=[]
    for u,v,w in F:
        k=0
        for x in bits:
            for y in bits:
                uu=[a+4*b for a,b in zip(u,x)]; vv=[a+4*b for a,b in zip(v,y)]
                if pair(uu,vv)%8: continue
                C=[uu,vv,[(-a-b)%8 for a,b in zip(uu,vv)]]; assert ok(C,8)
                assert (sum(g[tuple(t)] for t in C)-s(C,8))%8==0; k+=1
        n.append(k)
    print('commuting lifts per base context:',n,' all',sum(n),'fiber contexts satisfied by the assignment')
for name in ('fiber_doubling_counterexample.json','fiber_doubling_counterexample_all_lift.json'): check(name)
