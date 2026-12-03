#include "reference.hpp"
#include "verify.hpp"
int main(){return verify(reference({1,2,3,4},{5,6,7,8},2,2,2),{19,22,43,50})?0:1;}
