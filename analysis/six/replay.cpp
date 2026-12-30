// Replay every reachable history independently of the suffix table.
// Price comparison uses three integers. Monotone shortest paths have a closed form.
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <cassert>
#include <tuple>
#include <string>
#include <cstdlib>
using namespace std;
using I=int64_t;
struct Pt{
 int i,t;
 bool operator==(Pt q)const{return i==q.i&&t==q.t;}
};
Pt dirs[]={{1,0},{-1,0},{0,1},{0,-1},{1,-1},{-1,1},{1,1},{-1,-1}};
struct Price{
 int primary,steps,position;
 Price operator+(Price z)const{return {primary+z.primary,steps+z.steps,position+z.position};}
 bool operator<(Price z)const{
   return tie(primary,steps,position)<tie(z.primary,z.steps,z.position);
 }
};
int sgn(int x){return (x>0)-(x<0);}
Price way(Pt a,Pt b){
 int u=b.i-a.i,v=b.t-a.t;
 int diag=min(abs(u),abs(v)), straight=abs(abs(u)-abs(v));
 int price=diag*((u*v>0)?21:18)+straight*((abs(u)>abs(v))?12:13);
 int w=3*sgn(u)+sgn(v),w2=(abs(u)>abs(v)?3*sgn(u):sgn(v));
 // Sum of both endpoint positions over every step; smaller increments first.
 int pos=(diag+straight)*(6*a.i+2*a.t)+w*diag*diag+w2*straight*straight
              +2*diag*straight*min(w,w2);
 return {price,diag+straight,pos};
}
Price displacement[17][17];
struct Table{
 vector<array<int32_t,16>> edge;
 vector<uint8_t> wall;
 Table(const char*filename){
   ifstream f(filename,ios::binary); I size[4];f.read((char*)size,32);
   assert(f&&size[0]>0&&size[0]<=5000000);
   edge.resize(size[0]);wall.resize(size[0]);
   f.read((char*)edge.data(),size[0]*64);f.read((char*)wall.data(),size[0]);assert(f);
   for(auto&r:edge)for(auto i:r)assert(i>=-1&&i<size[0]);
 }
};
struct Traversal{
 Table &t; int horizon;
 Pt vertex[10]={};
 int label[10]={};
 Price paircost[10][10]={};
 I count[10]={},accepted[10]={},blocked[10]={};
 vector<unsigned char> seen;
 explicit Traversal(Table&u,int h):t(u),horizon(h),seen(u.edge.size()){}
 // Enumerate matchings by taking the rightmost odd vertex. Integer triples, no scalar packing.
 inline bool improve(int mask,Price sum,Price limit){
   if(!(sum<limit))return false;
   if(!mask)return true;
   int j=8;while(!(mask&(1<<j)))--j;
   int others=mask^(1<<j);
   for(int i=j-1;i>=0;--i)if(others&(1<<i))
     if(improve(others^(1<<i),sum+paircost[j][i],limit))return true;
   return false;
 }
 void test(int n,int id,int odd,Price used,int low,int high){
   assert(id>=0);seen[id]=1;count[n]++;
   assert(t.wall[id]==((vertex[n].t==low?2:0)+(vertex[n].t==high?1:0)));
   int suffix=0;
   if(n==horizon-1){
     for(int l=1;l<n;++l){suffix=t.edge[suffix][label[l]];assert(suffix>=0);}
   }
   for(int ang=0;ang<8;ang++){
      Pt q{vertex[n].i+dirs[ang].i,vertex[n].t+dirs[ang].t};
      bool repeated=false;
      for(int i=0;i<=n;i++)if(vertex[i]==q){repeated=true;break;}
      vertex[n+1]=q;
      if(!repeated){
        for(int i=0;i<=n;i++){
          Pt b=vertex[i];Price z=displacement[8+b.i-q.i][8+b.t-q.t];
          z.position+=z.steps*(6*q.i+2*q.t); paircost[n+1][i]=z;
        }
      }
      for(int bit:{0,1}){
        int key=8*bit+ang;
        int mask=bit?odd:odd^(1<<n)^(1<<(n+1));
        Price candidate=bit?used:used+paircost[n+1][n];
        bool ok=!repeated&&(bit||!improve(mask,{0,0,0},candidate));
        int dst=t.edge[id][key];assert(ok==(dst>=0));
        if(!ok){blocked[n]++;continue;}
        label[n]=key;
        accepted[n]++;
        if(n+1==horizon){assert(t.edge[suffix][key]==dst);}
        else test(n+1,dst,mask,candidate,min(low,q.t),max(high,q.t));
      }
   }
 }
 void run(){
   test(0,0,0,{0,0,0},0,0);
   assert(find(seen.begin(),seen.end(),0)==seen.end());
   for(int l=0;l<horizon;l++)cout<<"level "<<l<<" "<<count[l]<<" "<<accepted[l]<<" "<<blocked[l]<<endl;
 }
};
// Use the adjacency list of validated histories, and ceiling division after every sum.
// Whole-row time restrictions are derived from the physical direction, not label order.
void bound(const Table&t,int its,I scale,int affine){
  I w[2][3][17]={};
  for(int a=0;a<=affine;a++)for(int r=0;r<3;r++)for(int k=0;k<=16;k++){
    I x;cin>>x;assert(cin&&x>=0&&x<=scale);
    if(k<16){
      Pt q=dirs[k%8];
      if((r==1&&q.t>0)||(r==2&&q.t<0)||(a==1&&q.i>0))x=0;
    }
    w[a][r][k]=x;
  }
  int n=int(t.edge.size());vector<I> v(n,affine?0:scale),u(n);
  I minGap=INT64_MAX, maxRatio=0;
  for(int step=0;step<=its;step++){
    I top=*max_element(v.begin(),v.end());
    assert(top<(INT64_MAX-2*scale*scale)/(17*scale));
    #pragma omp parallel for num_threads(4) schedule(static)
    for(int i=0;i<n;i++){
      I best=0;
      for(int r=0;r<=2;r++){
        if(r&&!(r&t.wall[i]))continue;
        for(int a=0;a<=affine;a++){
          I s=a*scale*scale+v[0]*w[a][r][16];
          for(int j=0;j<16;j++){
             int dst=t.edge[i][j];if(dst>=0)s+=v[dst]*w[a][r][j];
          }
          best=max(best,s);
        }
      }
      u[i]=best;
    }
    if(step==its){
       for(int i=0;i<n;i++){
          assert(v[i]>0);minGap=min(minGap,v[i]*scale-u[i]);
          maxRatio=max(maxRatio,(u[i]+v[i]-1)/v[i]);
       }
    }else{
       for(int i=0;i<n;i++){
         v[i]=(u[i]+scale-1)/scale;
         if(affine&&step==109)v[i]=(101*v[i]+99)/100;
       }
    }
  }
  cout<<"bound "<<v[0]<<" "<<*min_element(v.begin(),v.end())<<" "<<maxRatio<<" "<<minGap<<endl;
}
int main(int argc,char**argv){
  assert(argc==3);
  for(int a=-8;a<=8;a++)for(int b=-8;b<=8;b++)
    displacement[a+8][b+8]=way({0,0},{a,b});
  Table g(argv[1]);Traversal check(g,stoi(argv[2]));check.run();
  int it,mode;I scale;
  while(cin>>it>>scale>>mode)bound(g,it,scale,mode);
}
