// Independent reverse propagation of the X component through a rotated Z memory.
// Index z ancillas by (row 1..d-1, check 0..(d-1)/2). The two extra vertices
// retain the logical bit and the even parity completion of the signature.
#include <vector>
#include <array>
#include <map>
#include <tuple>
#include <iostream>
#include <algorithm>
#include <cstdint>
#include <cassert>
using namespace std;
using I=int64_t;
const int L=0,R=1;
struct E{int u=0,v=0;};
E order(int a,int b){return a==b?E{}:E{min(a,b),max(a,b)};}
E add(E a,E b){
 if(!a.v)return b;
 if(!b.v)return a;
 if(a.u==b.u)return order(a.v,b.v);
 if(a.v==b.v)return order(a.u,b.u);
 if(a.u==b.v)return order(a.v,b.u);
 if(a.v==b.u)return order(a.u,b.v);
 assert(false);return {};
}
struct Profile {
 int t,i,b;
};
struct Edge{int v;int k;};
struct Graph{
 int d,T,g,h,n;
 vector<int> proj;
 vector<array<Edge,24>> row;vector<unsigned> sz;
 Graph(int D,int T_,int G):d(D),T(T_),g(G),h((D-1)/g),n((d+1)/2),
 proj(2+T*(D-1)*n),row(2+T*h*g),sz(row.size()){
    proj[0]=L;proj[1]=R;
    for(int v=2;v<int(proj.size());v++){
        int i=1+(v-2)/n%(d-1),b=(v-2)%n,t=(v-2)/n/(d-1);
        proj[v]=i>h?R:2+((t*h+i-1)*g+b*g/n);
    }
 }
 Profile unpack(int v){return {1+(v-2)/g/h,1+(v-2)/g%h,(v-2)%g};}
 void put(int u,int v,int k){
    if(u<2)return;
    unsigned &len=sz[u];auto &adj=row[u];
    for(unsigned j=0;j<len;j++)if(adj[j].v==v){adj[j].k+=k;return;}
    assert(len<adj.size());adj[len++]={v,k};
 }
 void event(E s,int K){
    int u=proj[s.u],v=proj[s.v];if(u==v)return;
    assert(u>1||v>1);
    put(u,v,K);put(v,u,K);
 }
 int check(){
    int m=(n+g-1)/g,visits=0;
    for(int node=2;node<int(row.size());node++){
        auto [t,i,c]=unpack(node); int time=t==T?2:t==1?0:1,acc=0;
        int kSame[2]={},kDiag[2]={},vertical=0,exit=0;
        int mask=0;
        for(unsigned j=0;j<sz[node];j++){
            auto [v,k]=row[node][j];visits++;
            if(v<2){
                assert((i==1&&v==L)||(i==h&&v==R));++acc;
                if(g==1){
                    int z=(v==L?(t==1?78*d-20:t==T?118*d-44:68*d-32):
                                 (t==1?70*d-12:t==T?126*d-52:68*d-32));
                    assert(k==z);
                }else{
                    int cap=(v==L&&t<T?160:320);
                    assert(k<=m*cap);
                }
                continue;
            }
            auto [t1,i1,c1]=unpack(v);int dt=t1-t,di=i1-i;
            assert(abs(dt)<=1&&abs(di)<=1&&abs(c-c1)<=1);
            if(c==c1){
                assert(di||dt);
                int key=3*(di+1)+dt+1;assert(!(mask&(1<<key)));mask|=1<<key;
                if(g==1){
                    int expected;
                    if(!di)expected=54*d+22;
                    else if(!dt)expected=(t==T?134*d-44:t==1?70*d-12:60*d-24);
                    else{
                        int sign=(max(i,i1)%2? -1:1);
                        expected=di*dt<0?16*d-8-8*sign:8*d+8*sign;
                    }
                    assert(k==expected);
                }else{
                    int cap= !di?108:!dt?(time==2?268:time==0?140:120):di*dt<0?32:16;
                    assert(k<=m*cap);
                }
            }else if(di){
                int &s=(dt?kDiag:kSame)[di>0];
                assert(!s);s=k;
            }else{
                assert(k<=16);vertical++;
            }
        }
        assert(acc==int(i==1)+int(i==h));
        if(g==1){
            for(int di=-1;di<=1;di++)for(int dt=-1;dt<=1;dt++){
                if(!di&&!dt)continue;
                bool exists=i+di>=1&&i+di<=h&&t+dt>=1&&t+dt<=T;
                assert(exists==bool(mask&(1<<(3*(di+1)+dt+1))));
            }
        }
        assert(vertical<=(time==0?1:time==1?2:3));
        if(i==h)assert(kSame[1]==0&&kDiag[1]==0);
        sort(kSame,kSame+2);sort(kDiag,kDiag+2);
        assert(kDiag[0]<=16&&kDiag[1]<=32);
        assert(kSame[0]<=(time==0?58:time==1?36:106));
        assert(kSame[1]<=(time==0?82:time==1?84:162));
    }
    return visits;
 }
};
void test(int d,int T,int g,int dump){
  int n=(d+1)/2;
  assert((d&1)&&T>=2&&g<=n&&g>1);
  Graph P(d,T,1),Q(d,T,g);
  vector<E> data(d*d),anc((d+1)*(d+1));
  map<pair<int,int>,array<int,3>> raw;
  auto z=[&](int r,int c,int t)->int{return 2+((t-1)*(d-1)+r-1)*n+c/2;};
  I count=0;
  auto event=[&](E p,int typ){
      count++;
      if(!p.v)return;
      if(dump){auto&a=raw[{p.u,p.v}];a[typ]+=typ==0?1:typ==1?2:4;}
      int k=typ==0?30:typ==1?20:8;
      P.event(p,k);Q.event(p,k);
  };
  // Transpose the final data readout, taking P on the first boundary.
  for(int i=0;i<d;i++)for(int j=0;j<d;j++){
     int v[2]={L,R};
     for(int r:{i,i+1})if(r>0&&r<d){
        int c=j+((j+r)&1);v[r-i]=z(r,c,T);
     }
     data[i*d+j]=order(v[0],v[1]);event(data[i*d+j],0);
  }
  // One complete gate schedule in reverse order. Last ancilla readout
  // occurs twice and cancels when the last two detector times are added.
  const int xv[]={1,-1,1,-1},yv[]={1,1,-1,-1};
  for(int t=T;t>=1;--t){
     for(int r=0;r<=d;r++)for(int c=0;c<=d;c++){
        bool x=(r+c)%2;
        if(x?(!c||c==d):(!r||r==d))continue;
        auto &a=anc[r*(d+1)+c];
        a={};
        if(!x&&t<T)a=order(z(r,c,t),z(r,c,t+1));
        if(!x)event(a,0); // readout
     }
     for(int k=3;k>=0;--k)for(int r=0;r<=d;r++)for(int c=0;c<=d;c++){
        bool x=(r+c)%2;
        if(x?(!c||c==d):(!r||r==d))continue;
        int i=r-((x?yv[k]:xv[k])<0),j=c-((x?xv[k]:yv[k])<0);
        if(i<0||i>=d||j<0||j>=d)continue;
        auto &a=anc[r*(d+1)+c], &b=data[i*d+j];
        E both=add(a,b);
        event(a,2);event(b,2);event(both,2);
        if(x)a=both;else b=both;
     }
     for(int r=0;r<=d;r++)for(int c=0;c<=d;c++){
        bool x=(r+c)%2;
        if(x?(!c||c==d):(!r||r==d))continue;
        auto a=anc[r*(d+1)+c];
        event(a,x?1:0); // Hadamard on X, reset on Z
     }
     for(auto b:data){
         event(b,1);
         if(t==1)event(b,0);
     }
  }
  if(dump)for(auto &p:raw)cout<<p.first.first<<' '<<p.first.second<<' '<<p.second[0]<<' '<<p.second[1]<<' '<<p.second[2]<<'\n';
  cout<<"case "<<d<<" "<<T<<" "<<g<<" "<<count<<" "<<P.check()<<" "<<Q.check()<<endl;
}
int main(){int d,T,g,dump;while(cin>>d>>T>>g>>dump)test(d,T,g,dump);}
