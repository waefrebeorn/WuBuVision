#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "wbu_image.h"
#include "wbu_moon_tokenizer.h"
#include "wbu_ort.h"

#define LLM_DIM 2048
#define LLM_VOCAB 51200
#define MOON_EMB 729
#define FULL_H 480
#define FULL_W 864

static int run_single(wbu_ort_session* sess, const char* in_name, const char* out_name,
                      void* indata, const int64_t* in_shape, int in_ndim,
                      void* outdata, const int64_t* out_shape, int out_ndim, int type){
    wbu_ort_memory_info* mi = NULL;
    if (wbu_ort_create_memory_info(&mi)) return 1;
    wbu_ort_value* in_t = NULL, *out_t = NULL;
    size_t inbytes = 1; for (int i=0;i<in_ndim;i++) inbytes *= (size_t)in_shape[i];
    size_t outbytes = 1; for (int i=0;i<out_ndim;i++) outbytes *= (size_t)out_shape[i];
    if (wbu_ort_create_tensor(mi, indata, inbytes*sizeof(float), in_shape, in_ndim, type, &in_t)) return 1;
    if (wbu_ort_create_tensor(mi, outdata, outbytes*sizeof(float), out_shape, out_ndim, type, &out_t)) return 1;
    const char* ins[1] = { in_name }; const char* outs[1] = { out_name };
    wbu_ort_value* inarr[1] = { in_t }; wbu_ort_value* outarr[1] = { out_t };
    wbu_ort_status st = wbu_ort_run_multi(sess, ins, inarr, 1, outs, 1, outarr);
    wbu_ort_release_value(in_t); wbu_ort_release_value(out_t); wbu_ort_release_memory_info(mi);
    return (st == WBU_ORT_OK) ? 0 : 1;
}

int main(int argc, char** argv){
    if (argc < 3) { fprintf(stderr, "usage: %s <image> <question> [vision_full.onnx] [llm2.onnx] [vocab] [merges]\n", argv[0]); return 2; }
    const char* image_path = argv[1];
    const char* question = argv[2];
    const char* emb_path   = argc > 3 ? argv[3] : "emb.bin";   /* precomputed (729,2048) floats */
    const char* llm_path   = argc > 4 ? argv[4] : "moondream2_llm2.onnx";
    const char* vocab_path = argc > 5 ? argv[5] : "tok_vocab.tsv";
    const char* merges_path= argc > 6 ? argv[6] : "tok_merges.txt";
    setbuf(stdout, NULL);

    wbu_image* img = wbu_image_load(image_path);
    if (!img) { fprintf(stderr, "image load fail\n"); return 1; }
    int W = wbu_image_w(img), H = wbu_image_h(img);
    printf("[img] %dx%d\n", W, H);

    /* load precomputed full-vision embeddings (729,2048) */
    static float emb[MOON_EMB*LLM_DIM];
    FILE* ef = fopen(emb_path, "rb");
    if (!ef) { fprintf(stderr, "emb load fail %s\n", emb_path); return 1; }
    if (fread(emb, sizeof(float), MOON_EMB*LLM_DIM, ef) != MOON_EMB*LLM_DIM) { fprintf(stderr,"emb read fail\n"); return 1; }
    fclose(ef);
    printf("[v] loaded embeds %dx%d\n", MOON_EMB, LLM_DIM);

    wbu_ort_env* env=NULL; wbu_ort_session_options* opts=NULL; wbu_ort_memory_info* mi=NULL;
    wbu_ort_session* lsess=NULL;
    wbu_ort_create_env(&env); wbu_ort_create_options(&opts);
    wbu_ort_create_memory_info(&mi);
    wchar_t wp[1024]; mbstowcs(wp, llm_path, 1023); wp[1023]=0;
    if (wbu_ort_create_session(env, wp, opts, &lsess)) { fprintf(stderr,"llm session fail\n"); return 1; }

    wbu_tokenizer* tok=NULL;
    if (wbu_tokenizer_load(&tok, vocab_path, merges_path)) { fprintf(stderr,"tok load fail\n"); return 1; }
    int64_t ids[4096]; int tlen = wbu_tokenizer_encode(tok, question, ids, 4096);
    printf("[tok] %d tokens\n", tlen);

    const char* in_names[2] = {"input_ids","vision_embeds"};
    const char* out_names[1] = {"logits"};
    int max_new = 64;
    int64_t cur[4096]; memcpy(cur, ids, tlen*sizeof(int64_t)); int clen = tlen;
    for (int step=0; step<max_new; step++){
        int N = 1 + MOON_EMB + clen;
        size_t logits_n = (size_t)N*LLM_VOCAB;
        float* logits = malloc(logits_n*sizeof(float));
        int64_t ishape[2]={1,clen}; int64_t vshape3[3]={1,MOON_EMB,LLM_DIM}; int64_t oshape[3]={1,N,LLM_VOCAB};
        wbu_ort_value* in_ids=NULL,*in_vis=NULL,*out_t=NULL;
        wbu_ort_create_tensor(mi, cur, clen*sizeof(int64_t), ishape, 2, 7, &in_ids);
        wbu_ort_create_tensor(mi, emb, sizeof(emb), vshape3, 3, 1, &in_vis);
        wbu_ort_create_tensor(mi, logits, logits_n*sizeof(float), oshape, 3, 1, &out_t);
        wbu_ort_value* ins[2]={in_ids,in_vis};
        if (wbu_ort_run_multi(lsess, in_names, ins, 2, out_names, 1, &out_t)!=WBU_ORT_OK){ fprintf(stderr,"llm run fail step %d\n",step); return 1; }
        float* last = logits + (size_t)(N-1)*LLM_VOCAB;
        int64_t next=0; float best=last[0];
        for (int v=1;v<LLM_VOCAB;v++) if (last[v]>best){best=last[v];next=v;}
        cur[clen++]=next;
        char partial[8192]; wbu_tokenizer_decode(tok, cur, clen, partial, sizeof(partial));
        fprintf(stderr, "step %d tok=%lld | %s\n", step, (long long)next, partial);
        if (next==50256) break;
        wbu_ort_release_value(in_ids);wbu_ort_release_value(in_vis);wbu_ort_release_value(out_t); free(logits);
    }
    char text[8192];
    wbu_tokenizer_decode(tok, cur, clen, text, sizeof(text));
    printf("ANSWER: %s\n", text);
    wbu_tokenizer_free(tok);
    wbu_ort_release_session(lsess);
    wbu_ort_release_memory_info(mi); wbu_ort_release_options(opts); wbu_ort_release_env(env);
    wbu_image_free(img);
    return 0;
}
