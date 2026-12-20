/* tok_test.c — minimal tokenizer decode test. Isolate whether wbu_tokenizer_decode works
 * at all (small known sequence) vs crashes only on the long/looped 80-token sequence. */
#include <stdio.h>
#include <string.h>
#include "wbu_moon_tokenizer.h"

int main(int argc,char**argv){
    const char* vocab = argc>1?argv[1]:"cache_scratch/tok_vocab.tsv";
    const char* merges = argc>2?argv[2]:"cache_scratch/tok_merges.txt";
    wbu_tokenizer* tok=NULL;
    if(wbu_tokenizer_load(&tok, vocab, merges)){ printf("LOAD FAIL\n"); return 1; }
    printf("tok loaded\n"); fflush(stdout);
    /* small known sequence: the BOS + a couple tokens */
    int64_t small[4] = {27, 9060, 29, 198};
    char out[512];
    wbu_tokenizer_decode(tok, small, 4, out, sizeof(out));
    printf("small decode OK: [%s]\n", out); fflush(stdout);
    /* the actual prompt (prefix+question) — this is what crashed before */
    int64_t prompt[64];
    int n = 0;
    const int64_t prefix[8]={27,9060,29,198,198,24361,25,22};
    for(int i=0;i<8;i++) prompt[n++]=prefix[i];
    /* encode the question to get its tokens */
    int64_t qids[256]; int ql = wbu_tokenizer_encode(tok, "Describe this image in one sentence.", qids, 256);
    printf("[tok_test] qids:"); for(int i=0;i<ql;i++) printf(" %lld",(long long)qids[i]); printf("\n");
    for(int i=0;i<ql && n<64;i++) prompt[n++]=qids[i];
    printf("[tok_test] full prompt ids (%d):", n); for(int i=0;i<n;i++) printf(" %lld",(long long)prompt[i]); printf("\n");
    printf("prompt len=%d, decoding...\n", n); fflush(stdout);
    char pout[2048];
    wbu_tokenizer_decode(tok, prompt, n, pout, sizeof(pout));
    printf("combine(16) decode len=%zu: [%s]\n", strlen(pout), pout);
    /* prefix(8) alone */
    char ppfx[512]; wbu_tokenizer_decode(tok, prompt, 8, ppfx, sizeof(ppfx));
    printf("prefix(8) decode len=%zu: [%s]\n", strlen(ppfx), ppfx);
    /* question(8) alone */
    char q[512]; wbu_tokenizer_decode(tok, prompt+8, 8, q, sizeof(q));
    printf("question(8) decode len=%zu: [%s]\n", strlen(q), q);
    /* scan each prefix token alone for a null */
    for(int i=0;i<8;i++){
        char one[256]; wbu_tokenizer_decode(tok, prompt+i, 1, one, sizeof(one));
        int nul = 0; for(int j=0;j<(int)strlen(one);j++) if(one[j]==0) nul++;
        printf("  prefix[%d]=%lld -> len=%zu nul=%d [%s]\n", i, prompt[i], strlen(one), nul, one);
    }
    return 0;
}