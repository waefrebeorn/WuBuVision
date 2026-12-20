#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "onnxruntime_c_api.h"
#define LLM_DIM 2048
#define LLM_VOCAB 51200
#define MOON_EMB 729
static const int64_t prefix[8] = {27, 9060, 29, 198, 198, 24361, 25, 220};
int main(int argc, char** argv){
    const char* llm = argc>1?argv[1]:"cache_scratch/moondream2_llm2.onnx";
    const char* embp = argc>2?argv[2]:"cache_scratch/emb.bin";
    int nthreads = argc>3?atoi(argv[3]):0;
    int nsteps = argc>4?atoi(argv[4]):3;
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    wbu_ort_env_dummy: ;
    OrtEnv* env=NULL; OrtSessionOptions* opts=NULL; OrtSession* sess=NULL;
    OrtStatus* st = api->CreateEnv((OrtLoggingLevel)3,"speed",&env); if(st){printf("env fail\n");return 1;}
    st = api->CreateSessionOptions(&opts); if(st){printf("opts fail\n");return 1;}
    if(nthreads>0) st = api->SetIntraOpNumThreads(opts, nthreads);
    if(st) printf("warn SetIntraOp threads=%d\n", nthreads);
    st = api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    wchar_t wp[1024]; mbstowcs(wp, llm, 1023); wp[1023]=0;
    st = api->CreateSession(env, wp, opts, &sess);
    if(st){ printf("session fail\n"); return 1; }
    printf("[load ok] threads=%d graph=ALL pattern=1  (%.0fs)\n", nthreads, 0);
    static float emb[MOON_EMB*LLM_DIM];
    FILE* ef=fopen(embp,"rb"); if(!ef){printf("emb fail\n");return 1;} fread(emb,4,sizeof(emb),ef); fclose(ef);
    wbu_ort_mem_dummy: ;
    OrtMemoryInfo* mi=NULL; st=api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mi);
    int64_t ids[4096]; for(int i=0;i<8;i++) ids[i]=prefix[i]; ids[8]=1234; ids[9]=5678; int tlen=10;
    int64_t cur[4096]; memcpy(cur,ids,tlen*sizeof(int64_t)); int clen=tlen;
    const char* in_names[2]={"input_ids","vision_embeds"}; const char* out_names[1]={"logits"};
    for(int step=0; step<nsteps; step++){
        int N=1+MOON_EMB+clen;
        float* logits=malloc((size_t)N*LLM_VOCAB*sizeof(float));
        int64_t ishape[2]={1,clen}; int64_t vshape[3]={1,MOON_EMB,LLM_DIM}; int64_t oshape[3]={1,N,LLM_VOCAB};
        OrtValue* in_ids,*in_vis,*out_t;
        api->CreateTensorWithDataAsOrtValue(mi,cur,clen*8,ishape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&in_ids);
        api->CreateTensorWithDataAsOrtValue(mi,emb,sizeof(emb),vshape,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in_vis);
        api->CreateTensorWithDataAsOrtValue(mi,logits,(size_t)N*LLM_VOCAB*4,oshape,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&out_t);
        wbu_ort_value_dummy:;
        const OrtValue* ins[2]={in_ids,in_vis}; OrtValue* outs[1]={out_t};
        clock_t s0=clock();
        st=api->Run(sess,NULL,in_names,ins,2,out_names,1,outs);
        double dt=(double)(clock()-s0)/CLOCKS_PER_SEC;
        if(st){printf("run fail step %d\n",step);return 1;}
        float* last=logits+(size_t)(N-1)*LLM_VOCAB;
        int64_t next=0; float best=last[0]; for(int v=1;v<LLM_VOCAB;v++) if(last[v]>best){best=last[v];next=v;}
        printf("  step %d: %.2fs  next=%lld (%.2f)\n", step, dt, (long long)next, best);
        cur[clen++]=next; free(logits);
        api->ReleaseValue(in_ids);api->ReleaseValue(in_vis);api->ReleaseValue(out_t);
        if(next==50256){printf("EOS\n");break;}
    }
    api->ReleaseSession(sess); api->ReleaseSessionOptions(opts); api->ReleaseEnv(env); api->ReleaseMemoryInfo(mi);
    return 0;
}
