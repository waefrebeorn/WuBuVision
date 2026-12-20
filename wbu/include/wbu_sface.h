#ifndef WBU_SFACE_H
#define WBU_SFACE_H
#include "wbu_image.h"
typedef struct wbu_sface wbu_sface;
wbu_sface* wbu_sface_create(const wchar_t* model_path);
/* embed a crop (x,y,w,h) normalized to 112x112; writes 128-float L2-ish vector */
int wbu_sface_embed(wbu_sface* sface, const wbu_image* img, int x, int y, int w, int h, float out[128]);
void wbu_sface_release(wbu_sface* sface);
#endif
