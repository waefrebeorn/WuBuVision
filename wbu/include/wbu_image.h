#ifndef WBU_IMAGE_H
#define WBU_IMAGE_H
#include <stddef.h>
/* Opaque decoded image (RGB888). Self-contained: loader + accessors only. */
typedef struct wbu_image wbu_image;
wbu_image* wbu_image_load(const char* path);
void wbu_image_free(wbu_image* img);
int wbu_image_w(const wbu_image* img);
int wbu_image_h(const wbu_image* img);
int wbu_image_ch(const wbu_image* img);
/* normalized RGB 0..1 at (x,y); 0 on OOB */
int wbu_image_get_rgb(const wbu_image* img, int x, int y, float* r, float* g, float* b);
#endif
