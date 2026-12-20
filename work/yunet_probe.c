/* yunet_probe.c — diagnose modular yunet on lena.jpg: print model
 * input/output names, run the modular preprocessing (640x640 0-1 RGB),
 * print ORT run error + max cls*obj score per stride + count above 0.5. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include "wbu_image.h"
#include "onnxruntime_c_api.h"

#define IN 640
static const char* YOUT[12]={"cls_8","cls_16","cls_32","obj_8","obj_16","obj_32","bbox_8","bbox_16","bbox_32","kps_8","kps_16","kps_32"};
static const int YSTRIDE[3]={8,16,32};
static const int YN[3]={6400,1600,400};

int main(int argc,char**argv){
    const char* imgpath = argc>1?argv[1]:"work/lena.jpg";
    const char* model = argc>2?argv[2]:"C:/Users/eman5/wubu/tools/models/yunet.onnx";
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env=NULL; OrtSessionOptions* opts=NULL; OrtSession* sess=NULL;
    OrtStatus* st = api->CreateEnv((OrtLoggingLevel)3,"probe",&env);
    api->CreateSessionOptions(&opts); api->SetIntraOpNumThreads(opts,4);
    wchar_t wp[512]; MultiByteToWideChar(CP_UTF8,0,model,-1,wp,511); wp[511]=0;
    st = api->CreateSession(env, wp, opts, &sess);
    if(st){ printf("SESSION FAIL\n"); return 1; }
    OrtAllocator* alloc=NULL; api->GetAllocatorWithDefaultOptions(&alloc);
    printf("=== model I/O names ===\n");
    size_t nin=0, nout=0;
    api->SessionGetInputCount(sess,&nin); api->SessionGetOutputCount(sess,&nout);
    printf("inputs=%zu outputs=%zu\n", nin, nout);
    char* nm=NULL;
    for(size_t i=0;i<nin;i++){ api->SessionGetInputName(sess,i,alloc,&nm); printf("  in[%zu]=%s\n",i,nm); api->AllocatorFree(alloc,nm); }
    for(size_t i=0;i<nout;i++){ api->SessionGetOutputName(sess,i,alloc,&nm); printf("  out[%zu]=%s\n",i,nm); api->AllocatorFree(alloc,nm); }
    /* (input shape not printed — api name varies by ORT version) */

    /* load image + preprocess to 640x640 0-1 RGB (like modular) */
    wbu_image* img = wbu_image_load(imgpath);
    if(!img){ printf("img load fail\n"); return 1; }
    int iw=wbu_image_w(img), ih=wbu_image_h(img);
    static float inbuf[1*3*IN*IN];
    for(int y=0;y<IN;y++)for(int x=0;x<IN;x++){
        int sx=x*iw/IN, sy=y*ih/IN; if(sx>=iw)sx=iw-1; if(sy>=ih)sy=ih-1;
        float r,g,b; wbu_image_get_rgb(img,sx,sy,&r,&g,&b);
        inbuf[(0*IN+y)*IN+x]=b; inbuf[(1*IN+y)*IN+x]=g; inbuf[(2*IN+y)*IN+x]=r; /* BGR */
    }
    OrtMemoryInfo* mi=NULL; api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mi);
    int64_t ishape[4]={1,3,IN,IN};
    OrtValue* in_t=NULL;
    api->CreateTensorWithDataAsOrtValue(mi,inbuf,sizeof(inbuf),ishape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in_t);
    /* run with the 12 names; if they don't match, ORT errors */
    float* outbuf[12]; OrtValue* outvals[12];
    for(int o=0;o<12;o++){ int n=YN[o%3]; int k=(o<6)?1:((o<9)?4:10); outbuf[o]=(float*)calloc(n*k,sizeof(float));
        int64_t os[3]={1,n,k}; api->CreateTensorWithDataAsOrtValue(mi,outbuf[o],(size_t)n*k*sizeof(float),os,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&outvals[o]); }
    const char* ins[1]={"input"}; const OrtValue* inarr[1]={in_t};
    st = api->Run(sess,NULL,ins,inarr,1,YOUT,12,outvals);
    if(st){ printf("RUN FAIL (names?)\n"); 
        /* try session default input name */
        printf("  -> try default input name\n");
        api->ReleaseValue(in_t);
        api->CreateTensorWithDataAsOrtValue(mi,inbuf,sizeof(inbuf),ishape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in_t);
        char* dname=NULL; api->SessionGetInputName(sess,0,alloc,&dname);
        const char* ins2[1]={dname}; const OrtValue* inarr2[1]={in_t};
        st = api->Run(sess,NULL,ins2,inarr2,1,YOUT,12,outvals);
        if(st){ printf("  RUN FAIL still: %s\n", "see log"); return 1; }
        printf("  RUN OK with default input name\n");
    } else printf("RUN OK\n");
    /* max scores per stride */
    for(int s_i=0;s_i<3;s_i++){
        int s=YSTRIDE[s_i], n=YN[s_i];
        float best=0; int bi=0;
        for(int i=0;i<n;i++){ float sc=1.f/(1.f+expf(-outbuf[s_i][i]))*1.f/(1.f+expf(-outbuf[3+s_i][i]));
            if(sc>best){best=sc;bi=i;} }
        printf("  stride %d (s=%d): n=%d max_score=%.4f at %d  %s\n", s_i, s, n, best, bi, best>0.5?"ABOVE 0.5":"below 0.5");
    }
    /* also test 0-255 scale (some exports expect that) */
    for(int o=0;o<12;o++){ int n=YN[o%3]; int k=(o<6)?1:((o<9)?4:10); outbuf[o]=(float*)calloc(n*k,sizeof(float));
        int64_t os[3]={1,n,k}; api->CreateTensorWithDataAsOrtValue(mi,outbuf[o],(size_t)n*k*sizeof(float),os,3,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&outvals[o]); }
    for(int y=0;y<IN;y++)for(int x=0;x<IN;x++){
        int sx=x*iw/IN, sy=y*ih/IN; if(sx>=iw)sx=iw-1; if(sy>=ih)sy=ih-1;
        float r,g,b; wbu_image_get_rgb(img,sx,sy,&r,&g,&b);
        inbuf[(0*IN+y)*IN+x]=b*255.f; inbuf[(1*IN+y)*IN+x]=g*255.f; inbuf[(2*IN+y)*IN+x]=r*255.f; /* BGR 0-255 */
    }
    api->ReleaseValue(in_t);
    api->CreateTensorWithDataAsOrtValue(mi,inbuf,sizeof(inbuf),ishape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in_t);
    st = api->Run(sess,NULL,ins,inarr,1,YOUT,12,outvals);
    if(!st){ printf("=== RGB 0-255 input ===\n");
        for(int s_i=0;s_i<3;s_i++){ int s=YSTRIDE[s_i], n=YN[s_i]; float best=0;
            for(int i=0;i<n;i++){ float sc=1.f/(1.f+expf(-outbuf[s_i][i]))*1.f/(1.f+expf(-outbuf[3+s_i][i]));
                if(sc>best)best=sc; }
            printf("  stride %d: max_score=%.4f %s\n", s_i, best, best>0.5?"ABOVE 0.5":"below 0.5"); }
    }
    printf("(lena.jpg is a clear face — if max_score low or run failed, preprocessing/names bug)\n");
    return 0;
}