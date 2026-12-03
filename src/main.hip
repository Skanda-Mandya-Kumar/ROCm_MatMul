#include "buffer.hpp"
#include "kernels.hpp"
#include "reference.hpp"
#include "verify.hpp"
#include "timer.hpp"
#include <iostream>
#include <random>
#include <string>
int main(int argc,char**argv){try{
 int m=argc>1?std::stoi(argv[1]):128,n=argc>2?std::stoi(argv[2]):128,k=argc>3?std::stoi(argv[3]):128;
 if(m<=0||n<=0||k<=0||m>8192||n>8192||k>8192)throw std::runtime_error("dimensions must be 1..8192");
 std::vector<float>a(size_t(m)*k),b(size_t(k)*n),c(size_t(m)*n);std::mt19937 rng(42);std::uniform_real_distribution<float>d(-1,1);for(auto&v:a)v=d(rng);for(auto&v:b)v=d(rng);
 auto ref=reference(a,b,m,n,k);Buffer<float> da(a.size()),db(b.size()),dc(c.size());da.upload(a.data());db.upload(b.data());
 std::cout<<"kernel,m,n,k,ms,tflops,pass\n";bool ok=true;
 using Fn=void(*)(const float*,const float*,float*,int,int,int);
 for(auto item:{std::pair<const char*,Fn>{"naive",naive},{"tiled",tiled},{"register",regtile}}){
 auto f=item.second;f(da.p,db.p,dc.p,m,n,k);check(hipDeviceSynchronize());Timer t;t.start();for(int i=0;i<10;++i)f(da.p,db.p,dc.p,m,n,k);float ms=t.stop()/10;dc.download(c.data());bool pass=verify(c,ref);ok&=pass;std::cout<<item.first<<','<<m<<','<<n<<','<<k<<','<<ms<<','<<2.0*m*n*k/(ms*1e9)<<','<<pass<<'\n';}return ok?0:1;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}}
