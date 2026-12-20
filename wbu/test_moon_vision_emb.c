#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "wbu_image.h"
#include "wbu_ort.h"
#define LLM_DIM 2048
#define MOON_EMB 729
#define FULL_H 480
#define FULL_W 864
int main(int argc, char** argv){
    if (argc < 4) { fprintf(stderr, "usage: %s <image> <vision_full.onnx> <out.bin>\n", argv[0]); return 2; }
    const char* image_path = argv[1];
    const char* vision_path = argv[2];
    const char* out_path = argv[3];
    setbuf(stdout, NULL);
    wbu_image* img = wbu_image_load(image_path);
    if (!img) { fprintf(stderr, "image load fail\n"); return 1; }
    printf("[img] %dx%d\n", wbu_image_w(img), wbu_image_h(img));
    static float fullimg[1*3*FULL_H*FULL_W];
    for (int y=0;y<FULL_H;y++) for (int x=0;x<FULL_W;x++) {
        float r,g,b; wbu_image_get_rgb(img, x, y, &r, &g, &b);
        fullimg[(0*3+0)*FULL_H*FULL_W + y*FULL_W + x] = r*255.0f;
        fullimg[(0*3+1)*FULL_H*FULL_W + y*FULL_W + x] = g*255.0f;
        fullimg[(0*3+2)*FULL_H*FULL_W + y*FULL_W + x] = b*255.0f;
    }
    static float emb[MOON_EMB*LLM_DIM];
    double inorm=0, isum=0; for(int i=0;i<1*3*FULL_H*FULL_W;i++){ inorm+=(double)fullimg[i]*fullimg[i]; isum+=fullimg[i]; }
    printf("[input] norm=%.4f sum=%.2f\n", sqrt(inorm), isum);
    printf("px R00=%f G00=%f B00=%f R01=%f G01=%f B01=%f\n",
        fullimg[0*FULL_H*FULL_W+0], fullimg[1*FULL_H*FULL_W+0], fullimg[2*FULL_H*FULL_W+0],
        fullimg[0*FULL_H*FULL_W+1], fullimg[1*FULL_H*FULL_W+1], fullimg[2*FULL_H*FULL_W+1]);
    { int my=240, mx=400;
      float r,g,b;
      int pts[4][2] = {{400,240},{240,400},{100,100},{400,100}};
      for (int pi=0; pi<4; pi++){ int x=pts[pi][0], y=pts[pi][1];
        wbu_image_get_rgb(img, x, y, &r,&g,&b);
        printf("get_rgb(x=%d,y=%d)=%.0f %.0f %.0f\n", x,y, r*255,g*255,b*255); }
      printf("MID y=%d x=%d R=%f G=%f B=%f\n", my, mx,
        fullimg[0*FULL_H*FULL_W + my*FULL_W + mx], fullimg[1*FULL_H*FULL_W + my*FULL_W + mx], fullimg[2*FULL_H*FULL_W + my*FULL_W + mx]); }
    wbu_ort_env* env=NULL; wbu_ort_session_options* opts=NULL; wbu_ort_memory_info* mi=NULL;
    wbu_ort_session* vsess=NULL;
    wbu_ort_create_env(&env); wbu_ort_create_options(&opts); wbu_ort_create_memory_info(&mi);
    wchar_t wp[1024]; mbstowcs(wp, vision_path, 1023); wp[1023]=0;
    if (wbu_ort_create_session(env, wp, opts, &vsess)) { fprintf(stderr,"vision session fail\n"); return 1; }
    int64_t vshape[4]={1,3,FULL_H,FULL_W}, eshape[2]={MOON_EMB,LLM_DIM};
    wbu_ort_memory_info* mi2=NULL; wbu_ort_create_memory_info(&mi2);
    wbu_ort_value* in_t=NULL,*out_t=NULL;
    size_t inbytes = 1*3*FULL_H*FULL_W*sizeof(float);
    size_t outbytes = MOON_EMB*LLM_DIM*sizeof(float);
    wbu_ort_create_tensor(mi2, fullimg, inbytes, vshape, 4, 1, &in_t);
    wbu_ort_create_tensor(mi2, emb, outbytes, eshape, 2, 1, &out_t);
    const char* ins[1]={"img"}; const char* outs[1]={"embeddings"};
    wbu_ort_value* inarr[1]={in_t}; wbu_ort_value* outarr[1]={out_t};
    if (wbu_ort_run_multi(vsess, ins, inarr, 1, outs, 1, outarr)!=WBU_ORT_OK){ fprintf(stderr,"vision run fail\n"); return 1; }
    printf("[v] embeds computed, norm check...\n");
    FILE* f=fopen(out_path,"wb");
    if(!f){fprintf(stderr,"out file fail\n");return 1;}
    fwrite(emb, sizeof(float), MOON_EMB*LLM_DIM, f);
    fclose(f);
    double s=0; for(int i=0;i<MOON_EMB*LLM_DIM;i++) s+= (double)emb[i]*emb[i];
    printf("[v] saved emb.bin, norm=%.1f\n", sqrt(s));
    wbu_ort_release_value(in_t); wbu_ort_release_value(out_t); wbu_ort_release_memory_info(mi2);
    wbu_ort_release_session(vsess); wbu_ort_release_memory_info(mi); wbu_ort_release_options(opts); wbu_ort_release_env(env);
    wbu_image_free(img);
    return 0;
}
