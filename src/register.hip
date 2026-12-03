#include "kernels.hpp"
#include "check.hpp"
__global__ void kernel(const float*a,const float*b,float*c,int m,int n,int k){
 __shared__ float as[16][16],bs[16][32];int x=threadIdx.x,y=threadIdx.y,i=blockIdx.y*16+y,j=blockIdx.x*32+x;float s=0,t=0;
 for(int p=0;p<k;p+=16){as[y][x]=(i<m&&p+x<k)?a[size_t(i)*k+p+x]:0;bs[y][x]=(p+y<k&&j<n)?b[size_t(p+y)*n+j]:0;bs[y][x+16]=(p+y<k&&j+16<n)?b[size_t(p+y)*n+j+16]:0;__syncthreads();
 for(int q=0;q<16;++q){float v=as[y][q];s=fmaf(v,bs[q][x],s);t=fmaf(v,bs[q][x+16],t);}__syncthreads();}
 if(i<m&&j<n)c[size_t(i)*n+j]=s;if(i<m&&j+16<n)c[size_t(i)*n+j+16]=t;
}
void regtile(const float*a,const float*b,float*c,int m,int n,int k){kernel<<<dim3((n+31)/32,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k);check(hipGetLastError());}
