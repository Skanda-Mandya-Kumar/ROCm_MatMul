#pragma once
#include <hip/hip_runtime.h>
void naive(const float*,const float*,float*,int,int,int);
void tiled(const float*,const float*,float*,int,int,int);
void regtile(const float*,const float*,float*,int,int,int);
