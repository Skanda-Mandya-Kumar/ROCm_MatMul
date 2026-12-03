#pragma once
#include <hip/hip_runtime.h>
#include <stdexcept>
inline void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
