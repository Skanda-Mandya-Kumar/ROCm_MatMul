#pragma once
#include <vector>
inline std::vector<float> reference(const std::vector<float>& a,const std::vector<float>& b,int m,int n,int k){
 std::vector<float> c(size_t(m)*n);
 for(int i=0;i<m;++i) for(int j=0;j<n;++j){double s=0;for(int p=0;p<k;++p)s+=double(a[size_t(i)*k+p])*b[size_t(p)*n+j];c[size_t(i)*n+j]=float(s);}return c;
}
