/* Entry point: includes ONLY wbu_engine.h (minimal facade — no god header). */
#include "wbu_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

int main(int argc, char** argv){
    setvbuf(stdout,NULL,_IONBF,0);
    if(argc<2){ printf("usage: wubuvision_c11 <image> [yunet.onnx] [sface.onnx]\n"); return 1; }
    static wchar_t yunet_w[512], sface_w[512];
    const wchar_t* yunet = L"C:/Users/eman5/wubu/tools/models/yunet.onnx";
    const wchar_t* sface = L"C:/Users/eman5/wubu/tools/models/sface.onnx";
    if(argc>2){ mbstowcs(yunet_w, argv[2], 511); yunet_w[511]=0; yunet=yunet_w; }
    if(argc>3){ mbstowcs(sface_w, argv[3], 511); sface_w[511]=0; sface=sface_w; }
    wbu_engine* e = wbu_engine_create(yunet, sface);
    if(!e){ fprintf(stderr,"engine create failed\n"); return 1; }
    wbu_face faces[64];
    int n = wbu_engine_detect_faces(e, argv[1], faces, 64);
    printf("[c11] yunet detected %d face(s)\n", n);
    for(int i=0;i<n&&i<8;i++)
        printf("  face%d x=%.0f y=%.0f w=%.0f h=%.0f score=%.2f\n",
               i, faces[i].x, faces[i].y, faces[i].w, faces[i].h, faces[i].score);
    wbu_engine_release(e);
    return 0;
}
