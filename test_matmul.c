#include <stdio.h>
#include <math.h>
#include "vk_compute.h"
int main(void){
  if(vk_init()){printf("VULKAN_INIT_FAIL\n");return 1;}
  int M=3,N=4,K=5;
  float A[15],B[20],C[12];
  for(int i=0;i<15;i++)A[i]=(float)(i%3); for(int i=0;i<20;i++)B[i]=(float)(i%4);
  if(vk_matmul(A,B,C,M,N,K)){printf("MATMUL_FAIL\n");return 1;}
  int ok=1;
  for(int r=0;r<M;r++)for(int c2=0;c2<N;c2++){float acc=0;for(int k=0;k<K;k++)acc+=A[r*K+k]*B[k*N+c2]; if(fabsf(acc-C[r*N+c2])>1e-3)ok=0;}
  printf("MATMUL %s (C[0]=%f C[11]=%f)\n", ok?"OK":"WRONG", C[0], C[11]);
  vk_shutdown(); return ok?0:2;
}
