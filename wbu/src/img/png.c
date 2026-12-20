/* wbu_image: self-contained PNG loader (signature/chunks, zlib inflate, unfilter, RGB888).
 * No dependency outside zlib + libc. Builds the opaque wbu_image from wbu_image.h. */
#include "wbu_image.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <zlib.h>

struct wbu_image { int w, h, ch; unsigned char* rgb; };

static uint32_t rd32(const unsigned char* p){ return (uint32_t)p[0]<<24|(uint32_t)p[1]<<16|(uint32_t)p[2]<<8|p[3]; }
static int paeth(int a,int b,int c){ int p=a+b-c,pa=abs(p-a),pb=abs(p-b),pc=abs(p-c); return (pa<=pb&&pa<=pc)?a:((pb<=pc)?b:c); }

static int load_png_rgb(const char* path, unsigned char** out, int* w, int* h){
    FILE* f=fopen(path,"rb"); if(!f) return 0;
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    unsigned char* buf=(unsigned char*)malloc(sz?sz:1);
    if(fread(buf,1,sz,f)!=(size_t)sz){fclose(f);free(buf);return 0;} fclose(f);
    if(sz<8||memcmp(buf,"\x89PNG\r\n\x1a\n",8)){free(buf);return 0;}
    unsigned char* ihdr=NULL; size_t ihdr_len=0; unsigned char* idat=NULL; size_t idat_len=0;
    size_t pos=8;
    while(pos+8<=sz){
        uint32_t len=rd32(buf+pos); const unsigned char* typ=buf+pos+4; size_t dat=pos+8;
        if(!memcmp(typ,"IHDR",4)){ ihdr=buf+dat; ihdr_len=len; }
        else if(!memcmp(typ,"IDAT",4)){ idat=realloc(idat,idat_len+len); memcpy(idat+idat_len,buf+dat,len); idat_len+=len; }
        pos = dat + len + 4;
    }
    free(buf);
    if(!ihdr||ihdr_len<13||!idat){free(idat);return 0;}
    int width=rd32(ihdr), height=rd32(ihdr+4), bitdepth=ihdr[8], colortype=ihdr[9];
    if(bitdepth!=8 || (colortype!=2&&colortype!=6&&colortype!=0)) { free(idat); return 0; }
    int channels = (colortype==6)?4:((colortype==2)?3:1);
    int stride = width*channels;
    z_stream zs; memset(&zs,0,sizeof(zs));
    if(inflateInit2(&zs,15)!=Z_OK){free(idat);return 0;}
    size_t outcap=(size_t)stride*height*2+1024; unsigned char* raw=(unsigned char*)malloc(outcap);
    zs.next_in=idat; zs.avail_in=(uInt)idat_len; zs.next_out=raw; zs.avail_out=(uInt)outcap;
    int zr=inflate(&zs,Z_FINISH); inflateEnd(&zs);
    if(zr!=Z_STREAM_END){free(idat);free(raw);return 0;}
    unsigned char* rgb=(unsigned char*)malloc((size_t)width*height*3);
    if(colortype==0){
        for(int y=0;y<height;y++){ const unsigned char* line=raw+(size_t)y*(stride+1); unsigned char* dst=rgb+(size_t)y*width*3;
            for(int x=0;x<width;x++){ int v=line[1+x]; dst[x*3]=v;dst[x*3+1]=v;dst[x*3+2]=v; } }
    } else {
            for(int y=0;y<height;y++){
                const unsigned char* line=raw+(size_t)y*(stride+1);
                unsigned char* dst=rgb+(size_t)y*width*3;
                const unsigned char* prev=(y>0)?rgb+(size_t)(y-1)*width*3:NULL;
                int filter=line[0];
                for(int x=0;x<width;x++){
                    if(channels==1){
                        int v=line[1+x];
                        int a=(x>0)?dst[(x-1)*3]:0;
                        int b=(y>0)?prev[x*3]:0;
                        int c2=(y>0&&x>0)?prev[(x-1)*3]:0;
                        int val=v;
                        if(filter==1) val=v+a; else if(filter==2) val=v+b; else if(filter==3) val=v+((a+b)>>1);
                        else if(filter==4) val=v+paeth(a,b,c2);
                        val&=255; dst[x*3]=dst[x*3+1]=dst[x*3+2]=(unsigned char)val;
                    } else {
                        for(int c=0;c<3;c++){
                            int src_idx = x*channels + c;
                            int v = line[1+src_idx];
                            int a = (x>0)?dst[(x-1)*3+c]:0;
                            int b = (y>0)?prev[x*3+c]:0;
                            int c2 = (y>0&&x>0)?prev[(x-1)*3+c]:0;
                            int val=v;
                            if(filter==1) val=v+a; else if(filter==2) val=v+b; else if(filter==3) val=v+((a+b)>>1);
                            else if(filter==4) val=v+paeth(a,b,c2);
                            val&=255; dst[x*3+c]=(unsigned char)val;
                        }
                    }
                }
            }
        }
    free(raw); free(idat);
    *out=rgb; *w=width; *h=height; return 1;
}

wbu_image* wbu_image_load(const char* path){
    unsigned char* rgb=NULL; int w=0,h=0;
    if(!load_png_rgb(path,&rgb,&w,&h)) return NULL;
    wbu_image* img=(wbu_image*)malloc(sizeof(wbu_image));
    if(!img){ free(rgb); return NULL; }
    img->w=w; img->h=h; img->ch=3; img->rgb=rgb;
    return img;
}
void wbu_image_free(wbu_image* img){ if(img){ free(img->rgb); free(img); } }
int wbu_image_w(const wbu_image* img){ return img->w; }
int wbu_image_h(const wbu_image* img){ return img->h; }
int wbu_image_ch(const wbu_image* img){ return img->ch; }
int wbu_image_get_rgb(const wbu_image* img, int x, int y, float* r, float* g, float* b){
    if(x<0||y<0||x>=img->w||y>=img->h) return 0;
    const unsigned char* p=img->rgb+((size_t)y*img->w+x)*3;
    *r=p[0]/255.f; *g=p[1]/255.f; *b=p[2]/255.f;
    return 1;
}
