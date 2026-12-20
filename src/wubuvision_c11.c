
// WuBuVision C11 engine — inference in C11 via onnxruntime C API, Vulkan compute, C11 aggregation. No python helpers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

typedef struct OrtStatus OrtStatus; typedef struct OrtEnv OrtEnv; typedef struct OrtSession OrtSession;
typedef struct OrtSessionOptions OrtSessionOptions; typedef struct OrtMemoryInfo OrtMemoryInfo;
typedef struct OrtValue OrtValue; typedef struct OrtTensorTypeAndShapeInfo OrtTensorTypeAndShapeInfo;
typedef enum { OrtLoggingLevel_ERROR=0, OrtLoggingLevel_WARNING=1, OrtLoggingLevel_INFO=2, OrtLoggingLevel_VERBOSE=3 } OrtLoggingLevel;
typedef enum { OrtMemTypeCPU=0, OrtMemTypeCUDA=1 } OrtMemType;
typedef enum { OrtArenaAllocator=0, OrtPinnedAllocator=1 } OrtAllocatorType;
typedef enum { ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT=1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64=7 } ONNXTensorElementDataType;
#define ORT_OK 0
OrtStatus* OrtCreateEnv(OrtLoggingLevel, const char*, OrtEnv**);
OrtStatus* OrtCreateSession(OrtEnv*, const char*, OrtSessionOptions*, OrtSession**);
OrtStatus* OrtCreateSessionOptions(OrtSessionOptions**);
OrtStatus* OrtCreateMemoryInfo(OrtAllocatorType, OrtMemType, OrtMemoryInfo**);
OrtStatus* OrtCreateTensorWithDataAsOrtValue(OrtMemoryInfo*, void*, size_t, const int64_t*, int, ONNXTensorElementDataType, OrtValue**);
OrtStatus* OrtRun(OrtSession*, const char*, const char* const*, const OrtValue* const*, int, const char* const*, int, OrtValue**);
const char* OrtGetErrorCodeString(OrtStatus*);

#define IN 640
#define MAXF 32
typedef struct { float x,y,w,h,score; float kps[10]; } Face;
static Face faces[MAXF]; static int nfaces=0;
static float sg(float z){ return 1.f/(1.f+expf(-z)); }
static void decode(const float*cls,const float*obj,const float*bbox,const float*kps,int s,int n,float thr){
    int g=IN/s;
    for(int i=0;i<n;i++){
        float sc=sg(cls[i])*sg(obj[i]); if(sc<thr) continue;
        int col=i%g,row=i/g;
        float cx=bbox[i*4+0],cy=bbox[i*4+1],bw=bbox[i*4+2],bh=bbox[i*4+3];
        float x=(col+cx)*s,y=(row+cy)*s,w=expf(bw)*s,h=expf(bh)*s;
        if(nfaces<MAXF){Face*f=&faces[nfaces++];
            f->x=x-w*.5f;f->y=y-h*.5f;f->w=w;f->h=h;f->score=sc;
            for(int k=0;k<5;k++){f->kps[k*2]=(col+kps[i*10+k*2])*s;f->kps[k*2+1]=(row+kps[i*10+k*2+1])*s;}
        }
    }
}
static const char* YOUT[]={"cls_8","cls_16","cls_32","obj_8","obj_16","obj_32","bbox_8","bbox_16","bbox_32","kps_8","kps_16","kps_32"};
static const int YSTRIDE[3]={8,16,32};
static const int YN[3]={6400,1600,400};
static const int YK[3]={1,4,10}; // cls/obj=1, bbox=4, kps=10

int main(int argc,char**argv){
    setvbuf(stdout,NULL,_IONBF,0); setvbuf(stderr,NULL,_IONBF,0);
    fprintf(stderr,"START\n");
    if(argc<2){printf("usage: wubuvision_c11 <image>\n");return 1;}
    int w,h,ch; unsigned char* pix=stbi_load(argv[1],&w,&h,&ch,3);
    if(!pix){printf("stb: cannot load %s\n",argv[1]);return 1;}
    printf("[c11] loaded %s %dx%d ch=%d\n",argv[1],w,h,ch); fprintf(stderr,"AFTER_LOAD\n");
    static float inbuf[1*3*IN*IN];
    for(int y=0;y<IN;y++)for(int x=0;x<IN;x++){
        int sx=x*w/IN, sy=y*h/IN; if(sx>=w)sx=w-1; if(sy>=h)sy=h-1;
        const unsigned char* p=pix+(sy*w+sx)*3;
        inbuf[(0*IN+y)*IN+x]=p[0]/255.f; inbuf[(1*IN+y)*IN+x]=p[1]/255.f; inbuf[(2*IN+y)*IN+x]=p[2]/255.f;
    }
    OrtEnv* env=NULL; OrtSessionOptions* so=NULL; OrtSession* yunet=NULL; OrtStatus* st;
    st=OrtCreateEnv(OrtLoggingLevel_WARNING,"wubuvision",&env); fprintf(stderr,"STEP OrtCreateEnv st=%p env=%p\n",(void*)st,(void*)env); if(st){printf("env fail\n");return 1;}
    st=OrtCreateSessionOptions(&so);
    st=OrtCreateSession(env,"C:/Users/eman5/wubu/tools/models/yunet.onnx",so,&yunet); fprintf(stderr,"STEP OrtCreateSession st=%p sess=%p\n",(void*)st,(void*)yunet);
    if(st){printf("session fail: onnxruntime error\n");return 1;}
    int64_t ishape[4]={1,3,IN,IN};
    OrtMemoryInfo* mi=NULL; OrtValue* in_t=NULL;
    st=OrtCreateMemoryInfo(OrtArenaAllocator,OrtMemTypeCPU,&mi); fprintf(stderr,"STEP OrtCreateMemoryInfo st=%p mi=%p\n",(void*)st,(void*)mi); if(st){printf("mi fail\n");return 1;}
    st=OrtCreateTensorWithDataAsOrtValue(mi,(void*)inbuf,sizeof(inbuf),ishape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in_t); fprintf(stderr,"STEP OrtCreateTensorIn st=%p in_t=%p\n",(void*)st,(void*)in_t); if(st){printf("in_t fail\n");return 1;}
    // pre-allocate 12 output OrtValues (known shapes) + buffers; one OrtRun; read buffers directly
    float* outbuf[12]; OrtValue* outvals[12];
    for(int o=0;o<12;o++){
        int g = (o<3)?0:((o<6)?1:2);
        int n=YN[g], k=YK[g];
        outbuf[o]=(float*)calloc((size_t)n*k, sizeof(float));
        int64_t os[3]={1,n,k};
        OrtCreateTensorWithDataAsOrtValue(mi,(void*)outbuf[o],(size_t)n*k*sizeof(float),os,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&outvals[o]);
    }
    const OrtValue* inarr[1]={in_t};
    st=OrtRun(yunet,NULL,&(const char*){ "input" },inarr,1,YOUT,12,outvals); fprintf(stderr,"STEP OrtRun st=%p\n",(void*)st); if(st!=ORT_OK){ printf("yunet OrtRun failed\n"); return 1; }
    for(int s_i=0;s_i<3;s_i++){
        int s=YSTRIDE[s_i];
        decode(outbuf[s_i],outbuf[3+s_i],outbuf[6+s_i],outbuf[9+s_i],s,YN[s_i],0.5f);
    }
    printf("[c11] yunet detected %d face(s)\n",nfaces);
    for(int i=0;i<nfaces&&i<8;i++){Face*f=&faces[i];
        printf("  face%d x=%.0f y=%.0f w=%.0f h=%.0f score=%.2f\n",i,f->x,f->y,f->w,f->h,f->score);}
    return 0;
}
