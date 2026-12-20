#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wbu_image.h"
#include "wbu_moon_vision.h"

int main(int argc, char** argv) {
    setbuf(stdout, NULL);
    if (argc < 3) { fprintf(stderr, "usage: %s <image> <vision.onnx>\n", argv[0]); return 2; }
    wbu_image* img = wbu_image_load(argv[1]);
    fprintf(stderr, "[dbg] image load=%p\n", (void*)img);
    if (!img) { fprintf(stderr, "failed to load image %s\n", argv[1]); return 2; }
    printf("[img] %dx%d ch=%d\n", wbu_image_w(img), wbu_image_h(img), wbu_image_ch(img));
    wbu_moon_vision* v = NULL;
    if (wbu_moon_vision_load(argv[2], &v) != 0) { fprintf(stderr, "failed to load vision onnx\n"); wbu_image_free(img); return 2; }
    printf("[v] loaded vision onnx\n");
    float* emb = (float*)calloc(WBU_MOON_EMB * WBU_MOON_DIM, sizeof(float));
    if (!emb) return 2;
    int rc = wbu_moon_vision_embed(v, img, emb);
    if (rc != 0) { fprintf(stderr, "embed failed rc=%d\n", rc); free(emb); wbu_moon_vision_free(v); wbu_image_free(img); return 2; }
    double sum = 0, mx = 0;
    for (int i = 0; i < WBU_MOON_EMB * WBU_MOON_DIM; i++) { sum += (double)emb[i]*emb[i]; if (fabs(emb[i]) > mx) mx = fabs(emb[i]); }
    printf("[emb] %dx%d  norm=%.1f  maxabs=%.3f  first4=[%.4f %.4f %.4f %.4f]\n",
           WBU_MOON_EMB, WBU_MOON_DIM, sqrt(sum), mx, emb[0], emb[1], emb[2], emb[3]);
    free(emb);
    wbu_moon_vision_free(v);
    wbu_image_free(img);
    printf("OK\n");
    return 0;
}
