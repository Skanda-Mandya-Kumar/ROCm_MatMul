#include "kernels.hpp"
#include "check.hpp"
constexpr int T=16;
__global__ void kernel(const float*a,const float*b,float*c,int m,int n,int k){
 __shared__ float as[T][T],bs[T][T];int x=threadIdx.x,y=threadIdx.y,i=blockIdx.y*T+y,j=blockIdx.x*T+x;float s=0;
 for(int p=0;p<k;p+=T){as[y][x]=(i<m&&p+x<k)?a[size_t(i)*k+p+x]:0;bs[y][x]=(p+y<k&&j<n)?b[size_t(p+y)*n+j]:0;__syncthreads();
 for(int q=0;q<T;++q)s=fmaf(as[y][q],bs[q][x],s);__syncthreads();}
 if(i<m&&j<n)c[size_t(i)*n+j]=s;
}
void tiled(const float*a,const float*b,float*c,int m,int n,int k){kernel<<<dim3((n+T-1)/T,(m+T-1)/T),dim3(T,T)>>>(a,b,c,m,n,k);check(hipGetLastError());}
