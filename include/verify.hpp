#pragma once
#include <cmath>
#include <vector>
inline bool verify(const std::vector<float>& a,const std::vector<float>& b,float atol=1e-3f,float rtol=1e-3f){if(a.size()!=b.size())return false;for(size_t i=0;i<a.size();++i)if(!std::isfinite(a[i])||!std::isfinite(b[i])||std::abs(a[i]-b[i])>atol+rtol*std::abs(b[i]))return false;return true;}
