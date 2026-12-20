#ifndef WBU_ENGINE_H
#define WBU_ENGINE_H
#include "wbu_yunet.h"   /* wbu_face */
/* Engine facade: owns yunet (+ optional sface/vulkan), orchestrates modules.
 * Includes only wbu_yunet.h — not a god header; main.c includes this alone. */
typedef struct wbu_engine wbu_engine;
wbu_engine* wbu_engine_create(const wchar_t* yunet_model, const wchar_t* sface_model);
int wbu_engine_detect_faces(wbu_engine* engine, const char* image_path, wbu_face* faces_out, int max_faces);
void wbu_engine_release(wbu_engine* engine);
#endif
