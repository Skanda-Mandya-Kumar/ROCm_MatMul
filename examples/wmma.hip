#include <rocwmma/rocwmma.hpp>
#include "buffer.hpp"
#include "verify.hpp"
#include <iostream>
using namespace rocwmma;
__global__ void matrix(const float16_t*a,const float16_t*b,float*c){
 fragment<matrix_a,16,16,16,float16_t,row_major> af;
 fragment<matrix_b,16,16,16,float16_t,row_major> bf;
 fragment<accumulator,16,16,16,float> cf;
 fill_fragment(cf,0.0f);load_matrix_sync(af,a,16);load_matrix_sync(bf,b,16);mma_sync(cf,af,bf,cf);store_matrix_sync(c,cf,16,mem_row_major);
}
int main(){try{hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));std::vector<float16_t>a(256,float16_t(1)),b(256,float16_t(2));std::vector<float>c(256);Buffer<float16_t> da(256),db(256);Buffer<float>dc(256);da.upload(a.data());db.upload(b.data());matrix<<<1,prop.warpSize>>>(da.p,db.p,dc.p);check(hipGetLastError());check(hipDeviceSynchronize());dc.download(c.data());bool ok=verify(c,std::vector<float>(256,32));std::cout<<"WMMA pass="<<ok<<"\n";return ok?0:1;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 2;}}
