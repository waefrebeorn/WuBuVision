#ifndef WBU_YUNET_H
#define WBU_YUNET_H
#include "wbu_image.h"
typedef struct { float x, y, w, h, score; float kps[10]; } wbu_face;
typedef struct wbu_yunet wbu_yunet;
wbu_yunet* wbu_yunet_create(const wchar_t* model_path);
int wbu_yunet_detect(wbu_yunet* yunet, const wbu_image* img, wbu_face* faces_out, int max_faces);
void wbu_yunet_release(wbu_yunet* yunet);
#endif
