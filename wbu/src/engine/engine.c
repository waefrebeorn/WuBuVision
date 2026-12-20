/* wbu_engine: facade. Owns the yunet detector (and sface when provided),
 * orchestrates image load -> detect, and releases everything. No god header:
 * this .c pulls in the module headers it needs; callers include only wbu_engine.h. */
#include "wbu_engine.h"
#include "wbu_image.h"
#include "wbu_yunet.h"
#include "wbu_sface.h"
#include <stdlib.h>

struct wbu_engine { wbu_yunet* yunet; wbu_sface* sface; };

wbu_engine* wbu_engine_create(const wchar_t* yunet_model, const wchar_t* sface_model){
    wbu_engine* e=(wbu_engine*)calloc(1,sizeof(wbu_engine));
    if(!e) return NULL;
    e->yunet=wbu_yunet_create(yunet_model);
    if(!e->yunet){ free(e); return NULL; }
    if(sface_model) e->sface=wbu_sface_create(sface_model); /* optional; NULL ok */
    return e;
}

int wbu_engine_detect_faces(wbu_engine* engine, const char* image_path, wbu_face* faces_out, int max_faces){
    if(!engine||!engine->yunet||!faces_out||max_faces<=0) return 0;
    wbu_image* img=wbu_image_load(image_path);
    if(!img) return 0;
    int n=wbu_yunet_detect(engine->yunet, img, faces_out, max_faces);
    wbu_image_free(img);
    return n;
}

void wbu_engine_release(wbu_engine* engine){
    if(!engine) return;
    if(engine->yunet) wbu_yunet_release(engine->yunet);
    if(engine->sface) wbu_sface_release(engine->sface);
    free(engine);
}
