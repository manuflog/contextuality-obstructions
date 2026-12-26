# Independent of the Python Todd-Coxeter: GAP, group from operator relations; character theory for dims and outcome entropies.
test:=function(d)
 local F,x1,z1,y1,x2,z2,y2,J,h,rel,com,sgn,G,iso,P,K,ir,c,deg,dims,ents,Z1,Z2,X1,Jp,a,b,k,n,w,p,mx,tot,q,qc,reps,chars,Z;
 F:=FreeGroup("x1","z1","y1","x2","z2","y2","J"); x1:=F.1;z1:=F.2;y1:=F.3;x2:=F.4;z2:=F.5;y2:=F.6;J:=F.7; h:=d/2;
 com:=function(a,b) return a*b*a^-1*b^-1; end;
 rel:=[J^2]; for a in [x1,z1,y1,x2,z2,y2] do Add(rel,a^d); Add(rel,com(J,a)); od;
 for a in [x1,z1,y1] do for b in [x2,z2,y2] do Add(rel,com(a,b)); od; od;     # contexts {.1,.2}
 Append(rel,[com(x1*z2,z1*x2), x1*z2*z1*x2*(y1*y2)^-1]);                       # P,Q,R
 Append(rel,[com(x1^h*z2,x2^h*z1), x1^h*z2*x2^h*z1*(x1^h*x2^h*z1*z2)^-1*J]);     # square: last context sign -1
 Append(rel,[com(x1^h*x2^h,z1*z2)]);
 for a in [x1*z2,z1*x2,y1*y2,x1*x2,z1*z2,x1*y2,z1*y2,x2*y1,z2*y1,x1^h*z2,x2^h*z1,x1^h*x2^h*z1*z2] do Add(rel,a^d); od;
 G:=F/rel; Print("rels ",Length(rel)," ab ",AbelianInvariants(G),"\n"); n:=Index(G,Subgroup(G,[G.1,G.2])); Print("index ",n,"\n"); n:=Size(G); Print("size ",n,"\n"); iso:=IsomorphismPermGroup(G); Print("iso\n"); P:=Image(iso);
 X1:=G.1^iso; Z1:=G.2^iso; Z2:=G.5^iso; Jp:=G.7^iso; K:=Comm(X1^-1,Z1^-1);
 Print("d=",d," |G|=",n," K central:",ForAll(GeneratorsOfGroup(P),g->g*K=K*g)," K^(d/2)=J:",K^h=Jp," J<>1:",Jp<>One(P),"\n");
 Z:=Center(P); Print("   |Z|=",Size(Z)," J,K in Z:",Jp in Z and K in Z," G/Z exponent ",Exponent(P/Z)," |G/Z|=",Size(P)/Size(Z),"\n");
end;
