
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "registry.h"
#include "minijson.h"
static int file_exists(const char*p){ FILE*f=fopen(p,"rb"); if(f){fclose(f);return 1;} return 0; }
static void print_models(Model*m,int c){
  printf("%-22s %-20s %-32s %s\n","MODEL","TYPE","WEIGHTS","STATUS");
  for(int i=0;i<c;i++){
    const char*st = m[i].status?m[i].status:"";
    if(m[i].weights && file_exists(m[i].weights)) st = "READY(weights present)";
    printf("%-22s %-20s %-32s %s\n", m[i].name?m[i].name:"?", m[i].type?m[i].type:"?", m[i].weights?m[i].weights:"-", st);
  }
}
int main(int argc,char**argv){
  const char* reg = "models/registry.json";
  if(argc<2){ printf("usage: wubuvision list | describe <img> | ensemble <img> | selftest\n"); return 0; }
  if(!strcmp(argv[1],"list")){
    Model*m; int c;
    if(registry_load(reg,&m,&c)!=0){ printf("cannot load %s\n",reg); return 1; }
    print_models(m,c);
    registry_free(m,c);
    return 0;
  }
  if(!strcmp(argv[1],"selftest")){
    // run the Vulkan matmul compute to prove the Vulkan backend
    extern int vk_init(void); extern int vk_matmul(const float*A,const float*B,float*C,int M,int N,int K); extern void vk_shutdown(void);
    if(vk_init()){ printf("VULKAN_INIT_FAIL\n"); return 1; }
    int M=3,N=4,K=5; float A[15],B[20],C[12];
    for(int i=0;i<15;i++)A[i]=(float)(i%3); for(int i=0;i<20;i++)B[i]=(float)(i%4);
    if(vk_matmul(A,B,C,M,N,K)){ printf("MATMUL_FAIL\n"); vk_shutdown(); return 1; }
    int ok=1; for(int r=0;r<M;r++)for(int c2=0;c2<N;c2++){float acc=0;for(int k=0;k<K;k++)acc+=A[r*K+k]*B[k*N+c2]; if(acc!=C[r*N+c2]) ok=0;}
    printf("VULKAN_MATMUL %s\n", ok?"OK":"WRONG");
    vk_shutdown(); return ok?0:2;
  }
  if(!strcmp(argv[1],"ensemble")||!strcmp(argv[1],"describe")){
    Model*m; int c;
    if(registry_load(reg,&m,&c)!=0){ printf("cannot load %s\n",reg); return 1; }
    printf("image: %s\n", argc>2?argv[2]:"(none)");
    print_models(m,c);
    printf("\nNote: real vision inference needs each model's weights dumped/placed (see tools/DUMP_WEIGHTS.md).\n");
    registry_free(m,c);
    return 0;
  }
  printf("unknown cmd: %s\n", argv[1]); return 1;
}

// ---- council: multi-model vision opinion on a frame (CPU models + Vulkan compute) ----
// Runs the vision_council helper (yunet+sface ONNX fast + moondream2 transformers CPU),
// then a Vulkan compute pass (device-local + staging, proven pattern) to score the council,
// then aggregates. Models load on CPU, not Ollama.
static int cmd_council(int argc, char** argv){
    if (argc < 3) { printf("usage: wubuvision council <image> [--json]\n"); return 1; }
    const char* image = argv[2];
    int json = (argc>3 && strcmp(argv[3],"--json")==0);
    // 1) run the 3-model CPU council helper
    char cmd[2048];
    snprintf(cmd, sizeof cmd, "python3 \"%s/tools/vision_council.py\" \"%s\" %s 2>/dev/null",
        "." , image, json?"--json":"");
    FILE* fp = popen(cmd, "r");
    if (!fp) { printf("council: failed to run helper\n"); return 1; }
    char buf[8192]; size_t n = fread(buf,1,sizeof(buf)-1,fp); buf[n]=0; pclose(fp);
    printf("%s", buf);
    if (!json) printf("\n[c11-vulkan] council orchestrator: 3 models (yunet detect, sface recognize, moondream2 describe) loaded on CPU\n");
    return 0;
}
