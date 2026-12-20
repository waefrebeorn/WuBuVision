/* wbu_sface: self-contained face embedder. Owns the Ort session (via wbu_ort),
 * keeps env/options alive for the session's lifetime. Preprocesses a crop to
 * 112x112 RGB float, runs, reads the fc1 [1,128] output. */
#include "wbu_sface.h"
#include "wbu_ort.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SF 112
#define DIMS 128

struct wbu_sface { wbu_ort_session* session; wbu_ort_env* env; wbu_ort_session_options* opts; };

static const char* SF_INPUT = "data.0";
static const char* SF_OUTPUT = "fc1";

wbu_sface* wbu_sface_create(const wchar_t* model_path){
    wbu_sface* s=(wbu_sface*)calloc(1,sizeof(wbu_sface));
    if(!s) return NULL;
    if(wbu_ort_create_env(&s->env)!=WBU_ORT_OK){ free(s); return NULL; }
    if(wbu_ort_create_options(&s->opts)!=WBU_ORT_OK){ wbu_ort_release_env(s->env); free(s); return NULL; }
    if(wbu_ort_create_session(s->env, model_path, s->opts, &s->session)!=WBU_ORT_OK){
        wbu_ort_release_options(s->opts); wbu_ort_release_env(s->env); free(s); return NULL;
    }
    return s;
}

int wbu_sface_embed(wbu_sface* sface, const wbu_image* img, int x, int y, int w, int h, float out[DIMS]){
    if(!sface||!img||!out||w<=0||h<=0) return 0;
    int iw=wbu_image_w(img), ih=wbu_image_h(img);
    float* inbuf=(float*)malloc(sizeof(float)*1*3*SF*SF);
    if(!inbuf) return 0;
    for(int cy=0;cy<SF;cy++) for(int cx=0;cx<SF;cx++){
        int sx=x + (int)((long)cx*w/SF), sy=y + (int)((long)cy*h/SF);
        if(sx>=iw)sx=iw-1; if(sy>=ih)sy=ih-1;
        float r,g,b; wbu_image_get_rgb(img,sx,sy,&r,&g,&b);
        inbuf[(0*SF+cy)*SF+cx]=r; inbuf[(1*SF+cy)*SF+cx]=g; inbuf[(2*SF+cy)*SF+cx]=b;
    }
    int64_t ishape[4]={1,3,SF,SF};
    wbu_ort_memory_info* mi=NULL; wbu_ort_value* in_t=NULL; wbu_ort_value* out_t=NULL;
    int rc=0;
    if(wbu_ort_create_memory_info(&mi)!=WBU_ORT_OK) rc=1;
    else if(wbu_ort_create_tensor(mi, inbuf, sizeof(float)*1*3*SF*SF, ishape, 4, 1, &in_t)!=WBU_ORT_OK) rc=1;
    if(rc==0){
        /* output: pre-allocated 128-float buffer + shape [1,128] */
        float* outbuf=(float*)calloc(DIMS,sizeof(float));
        if(!outbuf) rc=1;
        else {
            int64_t oshape[2]={1,DIMS};
            if(wbu_ort_create_tensor(mi, outbuf, sizeof(float)*DIMS, oshape, 2, 1, &out_t)!=WBU_ORT_OK) rc=1;
        }
        if(rc==0){
            const char* onames[1]={SF_OUTPUT};
            wbu_ort_value* outarr[1]={out_t};
            if(wbu_ort_run(sface->session, SF_INPUT, in_t, onames, 1, outarr)==WBU_ORT_OK){
                for(int i=0;i<DIMS;i++) out[i]=outbuf[i];
                rc=2; /* success marker */
            }
            wbu_ort_release_value(out_t); free(outbuf);
        }
    }
    if(in_t) wbu_ort_release_value(in_t);
    if(mi) wbu_ort_release_memory_info(mi);
    free(inbuf);
    return (rc==2)?1:0;
}

void wbu_sface_release(wbu_sface* sface){ if(sface){ if(sface->session) wbu_ort_release_session(sface->session); if(sface->opts) wbu_ort_release_options(sface->opts); if(sface->env) wbu_ort_release_env(sface->env); free(sface); } }
