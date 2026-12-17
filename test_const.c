#include <stdio.h>
#include "vk_compute.h"
int main(void){
  if(vk_init()){printf("INIT_FAIL\n");return 1;}
  int N=100; float C[N];
  // need a 1D matmul-style call; reuse vk_matmul with M=1,N=N,K=1 and B=1 -> C=A*1
  float A[1]={1.0f}, B[1]={1.0f};
  if(vk_matmul(A,B,C,1,N,1)){printf("MM_FAIL\n");return 1;}
  int ok=1; for(int i=0;i<N;i++) if(C[i]!=1.0f) ok=0;
  printf("CONST_WRITER %s (C[0]=%f C[N-1]=%f)\n", ok?"OK":"WRONG", C[0], C[N-1]);
  vk_shutdown(); return ok?0:2;
}
