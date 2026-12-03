#include <rocblas/rocblas.h>
#include "buffer.hpp"
#include "reference.hpp"
#include "verify.hpp"
#include "timer.hpp"
#include <iostream>
int main(){try{
 constexpr int m=31,n=47,k=19;std::vector<float>a(m*k),b(k*n),c(m*n);
 for(size_t i=0;i<a.size();++i)a[i]=float(int(i%13)-6)/7;
 for(size_t i=0;i<b.size();++i)b[i]=float(int(i%11)-5)/6;
 Buffer<float> da(a.size()),db(b.size()),dc(c.size());da.upload(a.data());db.upload(b.data());
 rocblas_handle h; if(rocblas_create_handle(&h)!=rocblas_status_success)return 2;
 float alpha=1,beta=0;auto run=[&](){return rocblas_sgemm(h,rocblas_operation_none,rocblas_operation_none,n,m,k,&alpha,db.p,n,da.p,k,&beta,dc.p,n);};
 if(run()!=rocblas_status_success){rocblas_destroy_handle(h);return 2;}check(hipDeviceSynchronize());Timer t;t.start();for(int i=0;i<10;++i)if(run()!=rocblas_status_success){rocblas_destroy_handle(h);return 2;}float ms=t.stop()/10;rocblas_destroy_handle(h);dc.download(c.data());bool pass=verify(c,reference(a,b,m,n,k));std::cout<<"rocBLAS ms="<<ms<<" pass="<<pass<<"\n";return pass?0:1;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 2;}}
