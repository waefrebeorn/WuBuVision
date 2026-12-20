/* ort_diag.c — run the Heliosoph int8 FIRST pass (inputs_embeds = vision729+text, empty past seq0)
 * with the RAW ORT api, print the detailed error. Diagnoses why test_moon_cli2 first pass fails. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "onnxruntime_c_api.h"

#define LLM_DIM 2048
#define VOCAB 51200
#define EMB 729
#define NLAY 24
#define NHEAD 32
#define HDIM 64
#define FIRST_SEQ 745

int main(int argc,char**argv){
    const char* model = argc>1?argv[1]:"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch/decoder_int8.onnx";
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env=NULL; OrtSessionOptions* opts=NULL; OrtSession* sess=NULL;
    api->CreateEnv((OrtLoggingLevel)3,"diag",&env);
    api->CreateSessionOptions(&opts);
    wchar_t wp[1024]; MultiByteToWideChar(CP_UTF8,0,model,-1,wp,1023); wp[1023]=0;
    if(api->CreateSession(env,wp,opts,&sess)){ printf("session fail\n"); return 1; }
    printf("session ok\n");
    OrtMemoryInfo* mi=NULL; api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mi);
    /* inputs_embeds [1,745,2048] — dummy (we just test if the input combo is accepted) */
    float* in = (float*)calloc((size_t)FIRST_SEQ*LLM_DIM, sizeof(float));
    int64_t ishape[3]={1, FIRST_SEQ, LLM_DIM};
    OrtValue* v_in=NULL; api->CreateTensorWithDataAsOrtValue(mi,in,(size_t)FIRST_SEQ*LLM_DIM*sizeof(float),ishape,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&v_in);
    int64_t* am=(int64_t*)malloc(sizeof(int64_t)*FIRST_SEQ); for(int i=0;i<FIRST_SEQ;i++)am[i]=1;
    int64_t amshape[2]={1,FIRST_SEQ};
    OrtValue* v_am=NULL; api->CreateTensorWithDataAsOrtValue(mi,am,sizeof(int64_t)*FIRST_SEQ,amshape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&v_am);
    int64_t* pid=(int64_t*)malloc(sizeof(int64_t)*FIRST_SEQ); for(int i=0;i<FIRST_SEQ;i++)pid[i]=i;
    int64_t pidshape[2]={1,FIRST_SEQ};
    OrtValue* v_pid=NULL; api->CreateTensorWithDataAsOrtValue(mi,pid,sizeof(int64_t)*FIRST_SEQ,pidshape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&v_pid);
    /* empty past seq0 */
    int64_t kshape0[4]={1,NHEAD,0,HDIM};
    float* z0=(float*)calloc(1,sizeof(float));
    /* per-layer unique names */
    char pkn[NLAY][64], pvn[NLAY][64], psk[NLAY][64], psv[NLAY][64];
    for(int l=0;l<NLAY;l++){
        snprintf(pkn[l],64,"past_key_values.%d.key",l);
        snprintf(pvn[l],64,"past_key_values.%d.value",l);
        snprintf(psk[l],64,"present.%d.key",l);
        snprintf(psv[l],64,"present.%d.value",l);
    }
    const char* in_names[3+NLAY*2]; OrtValue* in_vals[3+NLAY*2]; int ni=0;
    in_names[ni]="inputs_embeds"; in_vals[ni]=v_in; ni++;
    in_names[ni]="attention_mask"; in_vals[ni]=v_am; ni++;
    in_names[ni]="position_ids"; in_vals[ni]=v_pid; ni++;
    for(int l=0;l<NLAY;l++){
        OrtValue* vk=NULL; api->CreateTensorWithDataAsOrtValue(mi,z0,0,kshape0,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&vk);
        in_names[ni]=pkn[l]; in_vals[ni]=vk; ni++;
        OrtValue* vv=NULL; api->CreateTensorWithDataAsOrtValue(mi,z0,0,kshape0,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&vv);
        in_names[ni]=pvn[l]; in_vals[ni]=vv; ni++;
    }
    /* outputs: logits + present */
    int64_t lshape[3]={1,FIRST_SEQ,VOCAB};
    float* logits=(float*)malloc((size_t)FIRST_SEQ*VOCAB*sizeof(float));
    OrtValue* v_logits=NULL; api->CreateTensorWithDataAsOrtValue(mi,logits,(size_t)FIRST_SEQ*VOCAB*sizeof(float),lshape,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&v_logits);
    const char* out_names[1+NLAY*2]; OrtValue* out_vals[1+NLAY*2]; int no=0;
    out_names[no]="logits"; out_vals[no]=v_logits; no++;
    int64_t pshape[4]={1,NHEAD,FIRST_SEQ,HDIM};
    for(int l=0;l<NLAY;l++){
        float* pk=(float*)malloc((size_t)NHEAD*FIRST_SEQ*HDIM*sizeof(float));
        float* pv=(float*)malloc((size_t)NHEAD*FIRST_SEQ*HDIM*sizeof(float));
        OrtValue* pkk=NULL; api->CreateTensorWithDataAsOrtValue(mi,pk,(size_t)NHEAD*FIRST_SEQ*HDIM*sizeof(float),pshape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&pkk);
        out_names[no]=psk[l]; out_vals[no]=pkk; no++;
        OrtValue* pv2=NULL; api->CreateTensorWithDataAsOrtValue(mi,pv,(size_t)NHEAD*FIRST_SEQ*HDIM*sizeof(float),pshape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&pv2);
        out_names[no]=psv[l]; out_vals[no]=pv2; no++;
    }
    OrtStatus* st = api->Run(sess,NULL,in_names,in_vals,ni,out_names,no,out_vals);
    if(st){ printf("RUN FAIL: %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); }
    else printf("RUN OK (first pass accepted)\n");
    return 0;
}