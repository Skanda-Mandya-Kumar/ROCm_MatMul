#include "kernels.hpp"
#include "check.hpp"
__global__ void kernel(const float* a,const float* b,float* c,int m,int n,int k){
 int j=blockIdx.x*blockDim.x+threadIdx.x,i=blockIdx.y*blockDim.y+threadIdx.y;
 if(i<m&&j<n){float s=0;for(int p=0;p<k;++p)s=fmaf(a[size_t(i)*k+p],b[size_t(p)*n+j],s);c[size_t(i)*n+j]=s;}
}
void naive(const float*a,const float*b,float*c,int m,int n,int k){kernel<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k);check(hipGetLastError());}
