#include "wbu_moon_vision.h"
#include "wbu_ort.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

struct wbu_moon_vision {
    wbu_ort_env* env;
    wbu_ort_session_options* opts;
    wbu_ort_session* session;
};

int wbu_moon_vision_load(const char* model_path, wbu_moon_vision** out) {
    if (!model_path || !out) return 1;
    *out = NULL;
    wchar_t wpath[1024];
    if (MultiByteToWideChar(CP_UTF8, 0, model_path, -1, wpath, 1024) <= 0) return 1;
    wbu_moon_vision* v = (wbu_moon_vision*)calloc(1, sizeof(*v));
    if (!v) return 1;
    if (wbu_ort_create_env(&v->env) != WBU_ORT_OK) { free(v); return 1; }
    if (wbu_ort_create_options(&v->opts) != WBU_ORT_OK) { wbu_ort_release_env(v->env); free(v); return 1; }
    if (wbu_ort_create_session(v->env, wpath, v->opts, &v->session) != WBU_ORT_OK) {
        wbu_ort_release_options(v->opts); wbu_ort_release_env(v->env); free(v); return 1;
    }
    *out = v;
    return 0;
}

int wbu_moon_vision_embed(wbu_moon_vision* v, const wbu_image* img, float* out) {
    if (!v || !img || !out) return 1;
    int w = wbu_image_w(img), h = wbu_image_h(img);
    if (w <= 0 || h <= 0) return 1;
    /* Build (2,3,378,378) float NCHW: crop0 = top half, crop1 = bottom half. */
    static float inbuf[WBU_MOON_NCROP * 3 * WBU_MOON_CROP * WBU_MOON_CROP];
    for (int c = 0; c < WBU_MOON_NCROP; c++) {
        int y0 = (c == 0) ? 0 : h / 2;
        int y1 = (c == 0) ? (h / 2) : h;
        int ch = y1 - y0; if (ch <= 0) ch = 1;
        for (int y = 0; y < WBU_MOON_CROP; y++) {
            for (int x = 0; x < WBU_MOON_CROP; x++) {
                float fu = (float)x / (float)(WBU_MOON_CROP - 1);
                float fv = (float)y / (float)(WBU_MOON_CROP - 1);
                /* map into the source sub-rectangle [x0..x0+w) x [y0..y1) */
                float sx = fu * (float)(w - 1);
                float sy = y0 + fv * (float)(ch - 1);
                int xi = (int)sx, yi = (int)sy;
                if (xi < 0) xi = 0; if (xi >= w) xi = w - 1;
                if (yi < 0) yi = 0; if (yi >= h) yi = h - 1;
                float r, g, b;
                wbu_image_get_rgb(img, xi, yi, &r, &g, &b);
                int idx = ((c * 3 + 0) * WBU_MOON_CROP + y) * WBU_MOON_CROP + x;
                inbuf[idx] = r;
                inbuf[idx + WBU_MOON_CROP * WBU_MOON_CROP] = g;
                inbuf[idx + 2 * WBU_MOON_CROP * WBU_MOON_CROP] = b;
            }
        }
    }
    int64_t ishape[4] = {WBU_MOON_NCROP, 3, WBU_MOON_CROP, WBU_MOON_CROP};
    wbu_ort_memory_info* mi = NULL;
    wbu_ort_value* in_t = NULL;
    if (wbu_ort_create_memory_info(&mi) != WBU_ORT_OK) return 1;
    if (wbu_ort_create_tensor(mi, inbuf, sizeof(inbuf), ishape, 4, 1, &in_t) != WBU_ORT_OK) {
        wbu_ort_release_memory_info(mi); return 1;
    }
    static float outbuf[WBU_MOON_EMB * WBU_MOON_DIM];
    int64_t oshape[2] = {WBU_MOON_EMB, WBU_MOON_DIM};
    wbu_ort_value* out_t = NULL;
    if (wbu_ort_create_tensor(mi, outbuf, sizeof(outbuf), oshape, 2, 1, &out_t) != WBU_ORT_OK) {
        wbu_ort_release_value(in_t); wbu_ort_release_memory_info(mi); return 1;
    }
    const char* onames[1] = {"embeddings"};
    int rc = wbu_ort_run(v->session, "crops", in_t, onames, 1, &out_t);
    int ok = (rc == WBU_ORT_OK) ? 0 : 1;
    if (ok == 0) {
        memcpy(out, outbuf, sizeof(outbuf));
    }
    wbu_ort_release_value(in_t);
    wbu_ort_release_value(out_t);
    wbu_ort_release_memory_info(mi);
    return ok;
}

void wbu_moon_vision_free(wbu_moon_vision* v) {
    if (!v) return;
    wbu_ort_release_session(v->session);
    wbu_ort_release_options(v->opts);
    wbu_ort_release_env(v->env);
    free(v);
}
