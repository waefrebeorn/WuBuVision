/* wbu_yunet: self-contained detector. Owns the Ort session (via wbu_ort) and
 * keeps the OrtEnv/options alive for the session's lifetime (ORT must outlive
 * the session — see onnxruntime#18632). Preprocesses to 640x640 RGB float,
 * runs 12 outputs (cls/obj/bbox/kps at strides 8/16/32), decodes + NMS. */
#include "wbu_yunet.h"
#include "wbu_ort.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define IN 640
#define MAXF 64
#define NOUT 12

static const char* YOUT[NOUT]={"cls_8","cls_16","cls_32","obj_8","obj_16","obj_32","bbox_8","bbox_16","bbox_32","kps_8","kps_16","kps_32"};
static const int YSTRIDE[3]={8,16,32};
static const int YN[3]={6400,1600,400};

struct wbu_yunet { wbu_ort_session* session; wbu_ort_env* env; wbu_ort_session_options* opts; };

static float sigmoid(float z){ return 1.f/(1.f+expf(-z)); }

/* decode one stride level, bounded by cap */
static void decode_level(const float* cls,const float* obj,const float* bbox,const float* kps,
                         int s, int n, float thr, wbu_face* faces, int* nfaces, int cap){
    int g=IN/s;
    for(int i=0;i<n && *nfaces<cap;i++){
        float sc=sigmoid(cls[i])*sigmoid(obj[i]);
        if(sc<thr) continue;
        int col=i%g, row=i/g;
        float cx=bbox[i*4+0], cy=bbox[i*4+1], bw=bbox[i*4+2], bh=bbox[i*4+3];
        float x=(col+cx)*s, y=(row+cy)*s, w=expf(bw)*s, h=expf(bh)*s;
        wbu_face* f=&faces[(*nfaces)++];
        f->x=x-w*0.5f; f->y=y-h*0.5f; f->w=w; f->h=h; f->score=sc;
        for(int k=0;k<5;k++){ f->kps[k*2]=(col+kps[i*10+k*2])*s; f->kps[k*2+1]=(row+kps[i*10+k*2+1])*s; }
    }
}

static float iou(const wbu_face* a, const wbu_face* b){
    float x1=fmaxf(a->x,b->x), y1=fmaxf(a->y,b->y), x2=fminf(a->x+a->w,b->x+b->w), y2=fminf(a->y+a->h,b->y+b->h);
    float iw=x2-x1, ih=y2-y1; if(iw<=0||ih<=0) return 0;
    float inter=iw*ih, ua=a->w*a->h + b->w*b->h - inter;
    return ua>0? inter/ua : 0;
}
static void nms(wbu_face* faces, int* n, float thr){
    /* proper NMS: sort by score desc, then suppress overlapping (IoU>thr),
       reducing the count. (The old swap-only version left duplicates.) */
    int nfaces = *n;
    for (int i = 0; i < nfaces; i++)
        for (int j = i + 1; j < nfaces; j++)
            if (faces[j].score > faces[i].score) { wbu_face t = faces[i]; faces[i] = faces[j]; faces[j] = t; }
    int w = 0;
    for (int i = 0; i < nfaces; i++) {
        int keep = 1;
        for (int k = 0; k < w; k++)
            if (iou(&faces[k], &faces[i]) > thr) { keep = 0; break; }
        if (keep) faces[w++] = faces[i];
    }
    *n = w;
}

wbu_yunet* wbu_yunet_create(const wchar_t* model_path){
    wbu_yunet* y=(wbu_yunet*)calloc(1,sizeof(wbu_yunet));
    if(!y) return NULL;
    if(wbu_ort_create_env(&y->env)!=WBU_ORT_OK){ free(y); return NULL; }
    if(wbu_ort_create_options(&y->opts)!=WBU_ORT_OK){ wbu_ort_release_env(y->env); free(y); return NULL; }
    if(wbu_ort_create_session(y->env, model_path, y->opts, &y->session)!=WBU_ORT_OK){
        wbu_ort_release_options(y->opts); wbu_ort_release_env(y->env); free(y); return NULL;
    }
    /* env/opts kept alive — must outlive the session */
    return y;
}

int wbu_yunet_detect(wbu_yunet* yunet, const wbu_image* img, wbu_face* faces_out, int max_faces){
    if(!yunet||!img||!faces_out||max_faces<=0) return 0;
    int cap = max_faces<MAXF?max_faces:MAXF;
    float* inbuf=(float*)malloc(sizeof(float)*1*3*IN*IN);
    if(!inbuf) return 0;
    int iw=wbu_image_w(img), ih=wbu_image_h(img);
        /* YuNet opencv_zoo 2023mar: BGR 0..255, letterbox (preserve aspect,
           gray pad) to 640x640, no normalization. Stretch+RGB0-1 collapses scores. */
        float scale = (float)IN / (float)(iw > ih ? iw : ih);
        int nw = (int)(iw * scale), nh = (int)(ih * scale);
        if (nw < 1) nw = 1; if (nh < 1) nh = 1;
        int ox = (IN - nw) / 2, oy = (IN - nh) / 2;
        for (int y = 0; y < IN; y++) for (int x = 0; x < IN; x++) {
            inbuf[(0*IN+y)*IN+x] = 114; inbuf[(1*IN+y)*IN+x] = 114; inbuf[(2*IN+y)*IN+x] = 114;
        }
        for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
            int sx = (int)((float)x * iw / nw), sy = (int)((float)y * ih / nh);
            if (sx >= iw) sx = iw-1; if (sy >= ih) sy = ih-1;
            float r,g,b; wbu_image_get_rgb(img,sx,sy,&r,&g,&b);
            int dx=ox+x, dy=oy+y;
            inbuf[(0*IN+dy)*IN+dx]=b*255.f; inbuf[(1*IN+dy)*IN+dx]=g*255.f; inbuf[(2*IN+dy)*IN+dx]=r*255.f;
        }
    int64_t ishape[4]={1,3,IN,IN};
    wbu_ort_memory_info* mi=NULL; wbu_ort_value* in_t=NULL;
    if(wbu_ort_create_memory_info(&mi)!=WBU_ORT_OK){ free(inbuf); return 0; }
    if(wbu_ort_create_tensor(mi, inbuf, sizeof(float)*1*3*IN*IN, ishape, 4, 1, &in_t)!=WBU_ORT_OK){ wbu_ort_release_memory_info(mi); free(inbuf); return 0; }
    float* outbuf[NOUT]; wbu_ort_value* outvals[NOUT];
    int rc=0;
    for(int o=0;o<NOUT && rc==0;o++){
        int n=YN[o%3]; int k=(o<6)?1:((o<9)?4:10);
        outbuf[o]=(float*)calloc((size_t)n*k,sizeof(float));
        if(!outbuf[o]){ rc=1; break; }
        int64_t os[3]={1,n,k};
        if(wbu_ort_create_tensor(mi, outbuf[o], (size_t)n*k*sizeof(float), os, 3, 1, &outvals[o])!=WBU_ORT_OK){ rc=1; break; }
    }
    int nfaces=0;
    if(rc==0){
        if(wbu_ort_run(yunet->session, "input", in_t, YOUT, NOUT, outvals)==WBU_ORT_OK){
            for(int s_i=0;s_i<3;s_i++)
                decode_level(outbuf[s_i],outbuf[3+s_i],outbuf[6+s_i],outbuf[9+s_i],YSTRIDE[s_i],YN[s_i],0.5f,faces_out,&nfaces,cap);
            nms(faces_out,&nfaces,0.3f);
        }
        for(int o=0;o<NOUT;o++) if(outbuf[o]){ wbu_ort_release_value(outvals[o]); free(outbuf[o]); }
    }
    wbu_ort_release_memory_info(mi); wbu_ort_release_value(in_t); free(inbuf);
    return nfaces;
}

void wbu_yunet_release(wbu_yunet* yunet){ if(yunet){ if(yunet->session) wbu_ort_release_session(yunet->session); if(yunet->opts) wbu_ort_release_options(yunet->opts); if(yunet->env) wbu_ort_release_env(yunet->env); free(yunet); } }
