/* probe_io.c — C API: print input/output names + shapes (GetTensorTypeAndShape/GetDimensions). */
#include <stdio.h>
#include <wchar.h>
#include "onnxruntime_c_api.h"

int main(int argc,char**argv){
    if(argc<2){ fprintf(stderr,"usage: %s model.onnx\n",argv[0]); return 2; }
    const OrtApi* ORT = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env=NULL; OrtSessionOptions* opts=NULL; OrtSession* sess=NULL;
    ORT->CreateEnv((OrtLoggingLevel)3,"probe",&env);
    ORT->CreateSessionOptions(&opts);
    wchar_t wp[1024]; mbstowcs(wp,argv[1],1023); wp[1023]=0;
    if(ORT->CreateSession(env,wp,opts,&sess)){ fprintf(stderr,"session fail\n"); return 1; }
    OrtAllocator* alloc=NULL; ORT->GetAllocatorWithDefaultOptions(&alloc);
    size_t n=0;
    ORT->SessionGetInputCount(sess,&n);
    printf("=== INPUTS (%zu) ===\n",n);
    for(size_t i=0;i<n;i++){
        char* name=NULL; ORT->SessionGetInputName(sess,i,alloc,&name);
        OrtTypeInfo* ti=NULL;
        ORT->SessionGetInputTypeInfo(sess,i,&ti);
        OrtTensorTypeAndShapeInfo* shp=(OrtTensorTypeAndShapeInfo*)ti;
        size_t nd=0; ORT->GetDimensionsCount(shp,&nd);
        int64_t dims[64]; ORT->GetDimensions(shp,dims,nd);
        printf("in[%zu] %s : nd=%zu dims=[",i,name,nd);
        for(size_t d=0;d<nd;d++) printf("%lld ",(long long)dims[d]);
        printf("]\n");
        ORT->ReleaseTypeInfo(ti);
    }
    size_t m=0;
    ORT->SessionGetOutputCount(sess,&m);
    printf("=== OUTPUTS (%zu) ===\n",m);
    for(size_t i=0;i<m;i++){
        char* name=NULL; ORT->SessionGetOutputName(sess,i,alloc,&name);
        OrtTypeInfo* ti=NULL;
        ORT->SessionGetOutputTypeInfo(sess,i,&ti);
        OrtTensorTypeAndShapeInfo* shp=(OrtTensorTypeAndShapeInfo*)ti;
        size_t nd=0; ORT->GetDimensionsCount(shp,&nd);
        int64_t dims[64]; ORT->GetDimensions(shp,dims,nd);
        printf("out[%zu] %s : nd=%zu dims=[",i,name,nd);
        for(size_t d=0;d<nd;d++) printf("%lld ",(long long)dims[d]);
        printf("]\n");
        ORT->ReleaseTypeInfo(ti);
    }
    printf("(names not freed — probe only)\n");
    ORT->ReleaseSession(sess); ORT->ReleaseSessionOptions(opts); ORT->ReleaseEnv(env);
    return 0;
}