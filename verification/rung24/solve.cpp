// own Z_m (m=2,4) row reduction, incremental over subsets of lines
#include <bits/stdc++.h>
using namespace std; typedef unsigned char u8; const int W=256; // 255 vars + rhs at 255
struct St{ vector<array<u8,W>> p; vector<int> at; St():at(W,-1){} };
bool ins(St&S,array<u8,W> r,int m){ // returns false if inconsistent
  for(int c=0;c<W-1;c++){ if(!r[c])continue; int k=S.at[c];
    if(k<0){ S.at[c]=S.p.size(); S.p.push_back(r); if(m==4&&r[c]==2){ for(auto&x:r)x=(2*x)&3; continue;} return true; }
    auto&p=S.p[k];
    if(p[c]&1){ int f=(r[c]*p[c])&(m-1); for(int j=c;j<W;j++) r[j]=(r[j]+(m-f)*p[j])&(m-1); }
    else if(r[c]==2){ for(int j=c;j<W;j++) r[j]=(r[j]+3*p[j])&3; }
    else { array<u8,W> q=p; p=r; for(int j=c;j<W;j++) r[j]=(q[j]+2*p[j])&3; } }
  return r[W-1]==0; }
vector<array<u8,W>> B[2][15]; vector<char> R[2];
void rec(int m,int i,int mask,const St&S,bool bad){ int t=m==4;
  if(i==15){R[t][mask]=bad;return;}
  rec(m,i+1,mask,S,bad);
  if(bad){rec(m,i+1,mask|1<<i,S,true);return;}
  St Q=S; bool b=false; for(auto&r:B[t][i]) if(!ins(Q,r,m)){b=true;break;}
  rec(m,i+1,mask|1<<i,Q,b); }
int main(){ ifstream f("ctx.txt"); for(int i=0;i<15;i++){array<u8,W> r{};int a,s;for(int k=0;k<3;k++){f>>a;r[a]++;}f>>s;r[W-1]=s;B[0][i].push_back(r);}
 int n;f>>n;while(n--){int i,a,s;f>>i;array<u8,W> r{};for(int k=0;k<3;k++){f>>a;r[a]++;}f>>s;r[W-1]=s;B[1][i].push_back(r);}
 for(int t=0;t<2;t++){R[t].assign(1<<15,0);rec(t?4:2,0,0,St(),false);}
 ofstream o("res.txt");for(int k=0;k<1<<15;k++)o<<int(R[0][k])<<int(R[1][k])<<"\n"; }
