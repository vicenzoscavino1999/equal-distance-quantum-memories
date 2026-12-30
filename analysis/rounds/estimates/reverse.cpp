// Independent contraction on the original observed syndrome.
// Commands include (i) push an independent edge toggling two live
// parity variables (or one for a boundary); (ii) enforce a discharge
// equation by forcing its last edge and reusing its slot for a newly
// introduced vertex. The last w discharges give the logical mark.
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <omp.h>
#include <bit>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static_assert(std::numeric_limits<double>::digits==53);
static inline void accumulate(double *a, int n, int mask, double f){
    const int l=mask&-mask;
    double c=1-f;
    for(int k=0;k<n;k+=2*l){
        double *first=a+k,*second=a+(k^mask);
        for(int j=0;j<l;j++){
            const auto p=first[j],q=second[j];
            first[j]=c*p+f*q;second[j]=c*q+f*p;
        }
    }
}
static inline void enforce(double *a,int n,int m,double f,bool bit){
    // f=0 forces a zero into the retiring slot.
    double c=1-f;
    for(int k=0;k<n;k+=2*m){
        double *l=a+k,*h=a+k+m;
        if(bit)for(int j=0;j<m;j++){
            double u=l[j]; l[j]=c*h[j]; h[j]=f*u;
        }
        else for(int j=0;j<m;j++){l[j]*=c;h[j]*=f;}
    }
}
API void posterior(int nbits, int nops, int samples, int threads, const int32_t *cmd,
    const double *prob, const uint8_t *syn, int size, double *answer){
    const int n=1<<nbits;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<double> mem(n);
        std::vector<int> pop(n);
        for(int i=1;i<n;i++)pop[i]=pop[i>>1]^(i&1);
        #pragma omp for schedule(static)
        for(int r=0;r<samples;r++){
            auto *a=mem.data();std::fill(a,a+n,0);a[0]=1;
            for(int i=0;i<nops;i++){
                int mask=cmd[2*i],gate=cmd[2*i+1];
                if(gate<0)accumulate(a,n,mask,prob[i]);
                else enforce(a,n,mask,prob[i],syn[r*size+gate]!=0);
            }
            double mass[2]={0,0};
            for(int j=0;j<n;j++)mass[pop[j]]+=a[j];
            double d=mass[0]+mass[1];
            answer[2*r]=mass[1]/d;
            answer[2*r+1]=d;
        }
    }
}
