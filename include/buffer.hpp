#pragma once
#include "check.hpp"
template<class T> struct Buffer{
 T* p=nullptr; size_t count;
 explicit Buffer(size_t n):count(n){check(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
 ~Buffer(){hipFree(p);}
 Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
 void upload(const T* h){check(hipMemcpy(p,h,count*sizeof(T),hipMemcpyHostToDevice));}
 void download(T* h){check(hipMemcpy(h,p,count*sizeof(T),hipMemcpyDeviceToHost));}
};
