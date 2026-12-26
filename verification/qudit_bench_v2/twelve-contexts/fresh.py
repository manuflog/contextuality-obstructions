# fresh searches with new seeds: 12-context uniform weights
import sys,numpy as np,time
from game import *
D=int(sys.argv[1]); T=float(sys.argv[2]); rng=np.random.default_rng(777+D)
use={0,1,2,4,5,10,11,12,13,14,15,16}
w=np.array([0 if i not in use else (1/36 if i<15 else 1/24) for i,k in MEM]); 
kinds={9:[(((4,2),(1,1)),),'rand','comp'],10:[(((4,2),(2,1)),),(((2,2),(2,2),(2,1)),),'rand','comp'],12:[(((4,2),(2,2)),),(((2,2),(2,2),(2,2)),),'comp','rand',(((4,2),(4,1)),)],15:[(((4,2),(2,2),(2,1),(1,1)),),(((4,2),(4,1),(2,1),(1,1)),),'comp','comp','rand'],8:[(4,2),'rand','comp',(((2,2),(2,2)),)]}
best=0;t=time.time();n=0
while time.time()-t<T:
    k=kinds[D][n%len(kinds[D])]; e=float(rng.choice([.02,.1,.25,.5])); v,s=run(D,k,rng,e,w,tmax=40,tol=1e-10); n+=1
    if v>best+1e-9: best=v; print(D,n,str(k)[:40],e,'%.7f'%v,flush=True)
print('D',D,'runs',n,'best %.7f'%best)
