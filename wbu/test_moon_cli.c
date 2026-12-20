#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "wbu_image.h"
#include "wbu_moon_vision.h"
#include "wbu_moon_tokenizer.h"
#include "wbu_ort.h"

#define LLM_DIM 2048
#define LLM_VOCAB 51200
#define MOON_EMB 729

int main(int argc, char** argv){
    if (argc < 3) { fprintf(stderr, "usage: %s <image> <question> [vision.onnx] [llm2.onnx] [vocab.tsv] [merges.txt]\n", argv[0]); return 2; }
    const char* image_path = argv[1];
    const char* question = argv[2];
    const char* emb_path;
    const char* llm_path;
    const char* vocab_path;
    const char* merges_path;
    if (argc < 4 || !strstr(argv[3], ".bin")) { fprintf(stderr, "usage: %s <image> <question> <emb.bin> <llm2.onnx> [vocab.tsv] [merges.txt]\n", argv[0]); return 2; }
    emb_path = argv[3];
    llm_path = argc > 4 ? argv[4] : "cache_scratch/moondream2_llm2.onnx";
    vocab_path = argc > 5 ? argv[5] : "cache_scratch/tok_vocab.tsv";
    merges_path = argc > 6 ? argv[6] : "cache_scratch/tok_merges.txt";
    setbuf(stdout, NULL);

    wbu_image* img = wbu_image_load(image_path);
    if (!img) { fprintf(stderr, "image load fail\n"); return 1; }
    printf("[img] %dx%d ch=%d\n", wbu_image_w(img), wbu_image_h(img), wbu_image_ch(img));

    static float emb[MOON_EMB * LLM_DIM];
    {
        FILE* ef = fopen(emb_path, "rb");
        if (!ef) { fprintf(stderr, "emb load fail %s\n", emb_path); return 1; }
        if (fread(emb, sizeof(float), MOON_EMB*LLM_DIM, ef) != MOON_EMB*LLM_DIM) { fprintf(stderr,"emb read fail\n"); return 1; }
        fclose(ef);
        printf("[v] loaded full-vision emb.bin %dx%d\n", MOON_EMB, LLM_DIM);
    }

    wbu_tokenizer* tok = NULL;
    if (wbu_tokenizer_load(&tok, vocab_path, merges_path)) { fprintf(stderr, "tokenizer load fail\n"); return 1; }
    /* The model prepends the prefix "<image>\n\nQuestion: " before the question (hf_moondream.py line 20).
       Full LLM input_ids = prefix(8) + question(4) = 12 tokens. */
    static const int64_t prefix[8] = {27, 9060, 29, 198, 198, 24361, 25, 220};
    int64_t qids[4096]; int qlen = wbu_tokenizer_encode(tok, question, qids, 4096);
    int64_t ids[4096];
    for (int i=0;i<8;i++) ids[i]=prefix[i];
    for (int i=0;i<qlen;i++) ids[8+i]=qids[i];
    int tlen = 8 + qlen;
    printf("[tok] %d tokens (prefix+question)\n", tlen);

    /* LLM2 session */
    wbu_ort_env* env = NULL; wbu_ort_session_options* opts = NULL; wbu_ort_session* sess = NULL;
    wbu_ort_memory_info* mi = NULL;
    if (wbu_ort_create_env(&env)) return 1;
    if (wbu_ort_create_options(&opts)) return 1;
    wchar_t wpath[1024]; mbstowcs(wpath, llm_path, 1023); wpath[1023]=0;
    if (wbu_ort_create_session(env, wpath, opts, &sess)) { fprintf(stderr, "llm session load fail\n"); return 1; }
    if (wbu_ort_create_memory_info(&mi)) return 1;

    const char* in_names[2] = {"input_ids", "vision_embeds"};
    const char* out_names[1] = {"logits"};

    int max_new = 40;
    int64_t cur[4096]; memcpy(cur, ids, tlen * sizeof(int64_t)); int clen = tlen;
    for (int step = 0; step < max_new; step++) {
        int N = 1 + MOON_EMB + clen;
        size_t logits_n = (size_t)N * LLM_VOCAB;
        float* logits = malloc(logits_n * sizeof(float));
        if (!logits) { fprintf(stderr, "oom\n"); return 1; }
        /* input tensors */
        int64_t ishape[2] = {1, clen};
        wbu_ort_value* in_ids = NULL; wbu_ort_value* in_vis = NULL; wbu_ort_value* out_logits = NULL;
        if (wbu_ort_create_tensor(mi, cur, clen*sizeof(int64_t), ishape, 2, 7, &in_ids)) { fprintf(stderr,"in_ids tensor fail\n"); return 1; }
        int64_t vshape[3] = {1, MOON_EMB, LLM_DIM};
        if (wbu_ort_create_tensor(mi, emb, sizeof(emb), vshape, 3, 1, &in_vis)) { fprintf(stderr,"in_vis tensor fail\n"); return 1; }
        int64_t oshape[3] = {1, N, LLM_VOCAB};
        if (wbu_ort_create_tensor(mi, logits, logits_n*sizeof(float), oshape, 3, 1, &out_logits)) { fprintf(stderr,"out tensor fail\n"); return 1; }
        wbu_ort_value* ins[2] = { in_ids, in_vis };
        wbu_ort_status st = wbu_ort_run_multi(sess, in_names, ins, 2, out_names, 1, &out_logits);
        if (st != WBU_ORT_OK) { fprintf(stderr, "run fail step %d\n", step); return 1; }
        /* Read last-position logits: offset (N-1)*VOCAB */
        int readpos = (N-1);              /* vision-first-text-last (model order) */
        const char* rp = getenv("READPOS");
        if (rp) { if (!strcmp(rp,"text")) readpos = clen; else readpos = atoi(rp); }
        float* last = logits + (size_t)readpos * LLM_VOCAB;
        int64_t next = 0; float best = last[0];
        for (int v = 1; v < LLM_VOCAB; v++) if (last[v] > best) { best = last[v]; next = v; }
        printf("  step %d: next=%lld (%.3f)\n", step, (long long)next, best);
        cur[clen++] = next;
        if (next == 50256) break;  /* EOS */
        wbu_ort_release_value(in_ids); wbu_ort_release_value(in_vis); wbu_ort_release_value(out_logits);
        free(logits);
    }
    char text[8192];
    wbu_tokenizer_decode(tok, cur, clen, text, sizeof(text));
    printf("\nANSWER: %s\n", text);
    wbu_tokenizer_free(tok); wbu_ort_release_session(sess); wbu_ort_release_memory_info(mi);
    wbu_ort_release_options(opts); wbu_ort_release_env(env);
    wbu_image_free(img);
    return 0;
}
