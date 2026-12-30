// Enumerate the labelled path automaton of S3. Compile with standard C++17.
#include <array>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <cassert>
#include <string>
using namespace std;
using Row=array<int32_t,16>;
constexpr int X[8]={1,-1,0,0,1,-1,1,-1},Y[8]={0,0,1,-1,-1,1,1,-1};
constexpr int COST[4]={12,13,18,21}, L=10, Q=32;
constexpr int64_t L0=100000,C0=1000*L0;
struct Point {int x,y;};
int64_t unit(int k, Point p){return COST[k/2]*C0+L0+6*p.x+2*p.y+3*X[k]+Y[k];}
int64_t shortest[2*Q+1][2*Q+1];
int64_t dist(Point p,Point q){
    int64_t z=shortest[q.x-p.x+Q][q.y-p.y+Q];
    return z+((z+L0/2)/L0%1000)*(6*p.x+2*p.y);
}
void init(){
    for(int a=1;a<=2*Q;a++)for(int x=-Q;x<=Q;x++)for(int y=-Q;y<=Q;y++){
        if(abs(x)+abs(y)!=a)continue;
        int64_t c=INT64_MAX;
        for(int k=0;k<8;k++) if((!X[k]||X[k]*x>0)&&(!Y[k]||Y[k]*y>0))
            c=min(c,unit(k,{0,0})+dist({X[k],Y[k]},{x,y}));
        assert(c<INT64_MAX);shortest[x+Q][y+Q]=c;
    }
}
struct Path{
    int n=0;
    Point p[L+1]={{0,0}};
    int bits=0;
    int64_t cost=0;
    bool free_end(int k) const{
        Point q{p[n].x+X[k],p[n].y+Y[k]};
        for(int j=0;j<=n;j++)if(p[j].x==q.x&&p[j].y==q.y)return false;
        return true;
    }
    void push(int b){
        int k=b%8;
        if(b<8){bits^=(3<<n);cost+=unit(k,p[n]);}
        p[n+1]={p[n].x+X[k],p[n].y+Y[k]};n++;
    }
    int wall()const{
        int w=3;
        for(int i=0;i<n;i++){if(p[i].y>p[n].y)w&=2;if(p[i].y<p[n].y)w&=1;}
        return w;
    }
    bool cheaper(int mask,int64_t target)const{
        if(!mask)return target>0;
        int i=0;while(!(mask&(1<<i)))i++;
        mask^=1<<i;
        for(int j=i+1;j<=n;j++)if(mask&(1<<j)){
            auto z=dist(p[i],p[j]);
            if(z<target&&cheaper(mask^(1<<j),target-z))return true;
        }
        return false;
    }
    bool allowed()const{return !cheaper(bits,cost);}
    int menu()const{
        int flags=0;
        for(int k=0;k<8;k++)if(free_end(k)){
            flags|=1<<(k+8);
            auto t=*this;t.push(k);
            if(t.allowed()) flags|=1<<k;
        }
        return flags;
    }
};
struct Extra{int suffix,flags;uint8_t w;};
struct State {uint32_t word;int suffix;};
int main(int argc,char**argv){
    int K=stoi(argv[1]);assert(K>=3&&K<=8);
    init();
    vector<Row> T;vector<uint8_t> wall;vector<Extra> ext;
    vector<State> level={{0,0}};
    size_t start=0; uint64_t raw=0,edges=0;
    for(int n=0;n<=K-2;n++){
        size_t end=start+level.size();
        T.resize(end);wall.resize(end);
        vector<State> next;
        for(size_t i=start;i<end;i++){
            auto [word,suf]=level[i-start];Path p;
            for(int j=0;j<n;j++)p.push((word>>(4*j))&15);
            wall[i]=p.wall();T[i].fill(-1);
            int menu=p.menu();
            for(int k=0;k<8;k++)for(int b:{k+8,k})if(menu&(1<<b)){
                int f=(n==0)?0:T[suf][b];assert(f>=0&&size_t(f)<end);
                if(n<K-2){
                    T[i][b]=int(end+next.size());
                    next.push_back({word|(uint32_t(b)<<(4*n)),f});
                }else T[i][b]=f; // suffix before introducing longer states
            }
        }
        if(n==K-2){
            vector<Row> saved=T;
            for(size_t i=start;i<end;i++){
                auto word=level[i-start].word;Path p;
                for(int j=0;j<n;j++)p.push((word>>(4*j))&15);
                for(int b=0;b<16;b++)if(saved[i][b]>=0){
                    int f=saved[i][b];auto q=p;q.push(b);int w=q.wall();
                    int mask=q.menu();raw++;bool equal=(w==wall[f]);
                    for(int a=0;a<16;a++){
                        bool ok=(mask>>a)&1;
                        if(ok){assert(saved[f][a]>=0);edges++;}
                        if(ok!=(saved[f][a]>=0))equal=false;
                    }
                    if(!equal){
                        T[i][b]=int(end+ext.size());
                        ext.push_back({f,mask,uint8_t(w)});
                    }
                }
            }
        }
        start=end;level.swap(next);
        cerr<<n<<" prefix "<<end<<" extra "<<ext.size()<<endl;
    }
    ofstream file(argv[2],ios::binary);
    int64_t info[4]={int64_t(T.size()+ext.size()),int64_t(T.size()),int64_t(raw),int64_t(edges)};
    file.write((char*)info,sizeof(info));
    file.write((char*)T.data(),sizeof(Row)*T.size());
    for(auto e:ext){
        auto r=T[e.suffix];
        for(int a=0;a<16;a++)if(!(e.flags&(1<<a)))r[a]=-1;
        file.write((char*)r.data(),sizeof(r));
        wall.push_back(e.w);
    }
    file.write((char*)wall.data(),wall.size());file.close();assert(file);
    for(auto v:info)cerr<<v<<" ";cerr<<endl;
}