#ifndef WBU_MOON_VISION_H
#define WBU_MOON_VISION_H
#include <stddef.h>
#include "wbu_image.h"
/* Moondream2 vision encoder ONNX (exported from the real _run_vision_encoder pipeline).
 * Input: crops (2,3,378,378) float32 NCHW. Output: embeddings (729,2048) float32. */
#define WBU_MOON_CROP 378
#define WBU_MOON_NCROP 2
#define WBU_MOON_EMB 729
#define WBU_MOON_DIM 2048
typedef struct wbu_moon_vision wbu_moon_vision;
/* model_path: narrow path (converted to wide internally). Returns 0 on success. */
int wbu_moon_vision_load(const char* model_path, wbu_moon_vision** out);
/* Build 2 crops from img (top/bottom halves, bilinear-resized to 378x378), run the
 * vision encoder, write embeddings to out (729*2048 floats). Returns 0 on success. */
int wbu_moon_vision_embed(wbu_moon_vision* v, const wbu_image* img, float* out);
void wbu_moon_vision_free(wbu_moon_vision* v);
#endif
