#pragma once
#include "check.hpp"
struct Timer{hipEvent_t a,b;Timer(){check(hipEventCreate(&a));check(hipEventCreate(&b));}~Timer(){hipEventDestroy(a);hipEventDestroy(b);}void start(){check(hipEventRecord(a));}float stop(){check(hipEventRecord(b));check(hipEventSynchronize(b));float ms;check(hipEventElapsedTime(&ms,a,b));return ms;}};
