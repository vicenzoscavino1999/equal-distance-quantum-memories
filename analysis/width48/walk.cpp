// Stationary auxiliary walk. An outside vertex represents both free ends.
// Transition probabilities use exact integer arithmetic for dyadic priors.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <omp.h>
using U=std::uint64_t;
constexpr U S=1ull<<52;
struct Arc{int e,x;};
using Vec=std::vector<U>;
using List=std::vector<Arc>;
inline U uniform(std::mt19937_64 &r,U m){
    U k=r();
    if(k<m){U t=(-m)%m;while(k<t)k=r();}
    return k%m;
}
// Jump probabilities satisfy local flux balance at the entered vertex.
inline Arc jump(const List& l, int in, const Vec& w, std::mt19937_64& rng) {
    U W=0,s=0;
    for(const Arc a:l){if(a.e==in)s=W;W+=w[a.e];}
    U t=(2*s+uniform(rng,2*w[in]))+W;
    if(t>=2*W)t-=2*W;
    t>>=1;
    for(const Arc a:l){if(t<w[a.e])return a;t-=w[a.e];}
    std::abort();
}
extern "C" __declspec(dllexport)
void walk(int n,int E,int N,int T,int maxlen,int threads,int reports,
          const int* uv, const U* rate, const unsigned char* init, const U* seeds,
          const int* times,int* freq,U* summary,unsigned char* last){
    std::vector<List> gr(n+1);
    std::vector<int> mark(E);
    for(int i=0;i<E;i++){
        int u=uv[2*i],v=uv[2*i+1];
        mark[i]=(u==-2); if(u<0)u=n;
        gr[u].push_back(Arc{i,v});gr[v].push_back(Arc{i,u});
    }
    const List& ext=gr[n];
    #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
    for(int j=0;j<N;j++){
        std::mt19937_64 rng(seeds[j]);Vec w(E);
        U W=0;int y=0;
        for(int i=0;i<E;i++){
            int bit=init[j*E+i];w[i]=bit?S-rate[i]:rate[i];
            if(bit)y^=mark[i];
        }
        for(Arc a:ext)W+=w[a.e];
        std::vector<int> path(maxlen);
        U step=0,change=0,timeout=0,acc=0;
        int s=y,r=0;
        const int count=reports?T:times[j];
        for(int t=1;t<count;t++){
            U u=uniform(rng,W); Arc a=ext.back();
            for(Arc b:ext){if(u<w[b.e]){a=b;break;}u-=w[b.e];}
            int len=0,first=a.e;
            const U first_w=w[first];
            while(true){
                path[len++]=a.e;
                w[a.e]=S-w[a.e];
                if(a.x==n || len==maxlen)break;
                a=jump(gr[a.x],a.e,w,rng);
            }
            step+=len;
            bool ok=a.x==n;
            if(ok){
                U newW=W;
                if(a.e!=first)newW=W-first_w+w[first]-(S-w[a.e])+w[a.e];
                ok=(newW<=W||uniform(rng,newW)<W);
                if(ok){
                    W=newW;
                    int delta=mark[first]^mark[a.e];
                    y^=delta;change+=delta;acc++;
                }
            }else timeout++;
            if(!ok)for(int i=0;i<len;i++)w[path[i]]=S-w[path[i]];
            s+=y;
            if(r<reports&&t+1==times[r])freq[j*reports+r++]=s;
        }
        if(!reports)freq[j]=s;
        summary[4*j]=step;summary[4*j+1]=change;summary[4*j+2]=timeout;summary[4*j+3]=acc;
        for(int i=0;i<E;i++)last[j*E+i]=(w[i]>S/2);
    }
}

