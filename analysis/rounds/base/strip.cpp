// Exact sum-product on a strip, with positive arithmetic. One bit per
// time slice plus one carry for the diagonal link to the next slice.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits==53);
#include <cstddef>
#include <cstdint>
#include <omp.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using Vec=std::vector<double>;
inline void mix(double* p, int n, int a, int b, double prob){
    const double q=1.0-prob;
    const int gap=std::min(a,b);
    const int other=std::max(a,b);
    for(int i=0;i<n;i+=2*other)
        for(int j=0;j<gap;++j){
            double x=p[i+j],y=p[i+other+gap+j];
            p[i+j]=q*x+prob*y; p[i+other+gap+j]=q*y+prob*x;
            x=p[i+gap+j];y=p[i+other+j];
            p[i+gap+j]=q*x+prob*y; p[i+other+j]=q*y+prob*x;
        }
}
static double calc(int w,int h,const double* p,Vec& tmp){
    const int n=1<<w;
    double* a=tmp.data(); double* b=a+2*n;
    // Boundary edges in the first and last w entries, then 4*w per layer.
    a[0]=1;
    for(int t=0;t<w;t++){
        const double u=p[t];
        for(int j=0;j<(1<<t);j++){
            a[j+(1<<t)]=a[j]*u;
            a[j]*=1-u;
        }
    }
    const double* final=p+w;
    p+=2*w;
    for(int l=0;l<h;l++,p+=4*w){
        for(int t=0;t+1<w;t++) mix(a,n,1<<t,2<<t,p[t]);
        if(l==h-1)break;
        std::fill(a+n,a+2*n,0.0);
        for(int t=0;t<w;t++){
            const int step=1<<t;
            if(t>0)mix(a,2*n,step,step/2,p[2*w+t]);
            const double u=p[w+t],v=p[3*w+t];
            const double k00=(1-u)*(1-v),k10=u*(1-v),k01=(1-u)*v,k11=u*v;
            for(int i=0;i<n;i+=2*step){
                for(int j=i;j<i+step;j++){
                    const double x=a[j],y=a[j+step],z=a[j+n],s=a[j+n+step];
                    b[j]=k00*x+k10*s;
                    b[j+step]=k00*z+k10*y;
                    b[j+n]=k11*z+k01*y;
                    b[j+n+step]=k11*x+k01*s;
                }
            }
            std::swap(a,b);
        }
    }
    // Parity of the right boundary determines the logical label difference.
    // Group sums in pairs (positive operations only).
    for(int t=w-1;t>=0;t--){
        const int step=1<<t;
        const double u=final[t];
        if(t==w-1){
            for(int j=0;j<step;j++){
                a[j+n]=u*a[j+step];
                a[j]*=(1-u);
            }
        }else{
            for(int j=0;j<step;j++){
                a[j]=(1-u)*a[j]+u*a[n+j+step];
                a[n+j]=(1-u)*a[n+j]+u*a[j+step];
            }
        }
    }
    const double evidence=a[0]+a[n];
    if(!(evidence>=0x1p-600 && evidence<2.0))return -1;
    return std::min(a[0],a[n])/evidence;
}
API void contract(int w,int h,int shots,int threads,const double* in,double* out){
    const std::size_t pitch=(2+4*h)*w;
    #pragma omp parallel num_threads(threads)
    {
        Vec tmp(std::size_t(4)<<w);
        #pragma omp for schedule(static)
        for(int i=0;i<shots;i++)
            out[i]=calc(w,h,in+i*pitch,tmp);
    }
}
