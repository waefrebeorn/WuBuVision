#include "wbu_vulkan.h"
#include <stdio.h>
#include <math.h>
int main(int argc,char**argv){
    setvbuf(stdout,NULL,_IONBF,0);
    const char* spv = (argc>1)?argv[1]:"shaders/matmul.spv";
    wbu_vulkan* v = wbu_vulkan_create();
    if(!v){ printf("VULKAN_CREATE_FAILED (spv=%s)\n", spv); return 1; }
    printf("VULKAN_OK\n");
    float A[6]={1,2,3,4,5,6}; float B[6]={7,8,9,10,11,12}; float C[4]; float CPU[4];
    for(int i=0;i<2;i++)for(int j=0;j<2;j++){ float s=0; for(int k=0;k<3;k++) s+=A[i*3+k]*B[k*2+j]; CPU[i*2+j]=s; }
    int rc = wbu_vulkan_matmul(v, A, B, 2, 2, 3, C);
    printf("MATMUL rc=%d C=[%g %g %g %g] CPU=[%g %g %g %g]\n", rc, C[0],C[1],C[2],C[3], CPU[0],CPU[1],CPU[2],CPU[3]);
    int ok = (rc==0 && fabs(C[0]-CPU[0])<1e-3 && fabs(C[1]-CPU[1])<1e-3 && fabs(C[2]-CPU[2])<1e-3 && fabs(C[3]-CPU[3])<1e-3);
    printf("VULKAN_MATMUL_%s\n", ok?"PASS":"FAIL");
    wbu_vulkan_release(v);
    return ok?0:2;
}
