# solution group of the 12-context family; J central involution. H_i, A,... eliminated by their defining contexts after imposing commutation.
f:=function(d) local F,x,z,u,w,J,h,p,q,r,e,b,H,G2,a,m,n,t,R,c,gens,G,o,ctx,K; h:=d/2;
F:=FreeGroup("x1","z1","x2","z2","P","Q","R","E1","B","H1","H2","A","M1","M2","T","J");o:=GeneratorsOfGroup(F);
x:=o[1];z:=o[2];u:=o[3];w:=o[4];J:=o[16];
ctx:=[[1,4,5,0],[2,3,6,0],[5,6,7,0],[1,3,8,0],[2,4,9,0],[10,11,12,0],[10,4,13,0],[11,2,14,0],[13,14,15,0],[12,9,15,1]];
R:=[J^2]; for c in o{[1..15]} do Add(R,c^d); Add(R,Comm(c,J)); od;
for c in ctx do Add(R,Comm(o[c[1]],o[c[2]])); Add(R,Comm(o[c[1]],o[c[3]])); Add(R,Comm(o[c[2]],o[c[3]])); Add(R,o[c[1]]*o[c[2]]*o[c[3]]^-1*J^c[4]); od;
Add(R,x^h*o[10]^-1); Add(R,u^h*o[11]^-1);
G:=F/R; return G; end;;
for d in [2,4,6] do G:=f(d); g:=GeneratorsOfGroup(G); I:=Image(IsomorphismPermGroup(G)); i:=IsomorphismPermGroup(G); K:=Comm(g[1]^-1,g[2]^-1);
Print("d=",d," order ",Size(G)," center ",Size(Center(Image(i)))," K central ",Image(i,K) in Center(Image(i))," K^h=J ",Image(i,K^(d/2))=Image(i,g[16])," J<>1 ",Image(i,g[16])<>(),"\n"); od;
G:=f(8);; Print("d=8 order ",Size(G),"\n");
QUIT;
