#include <stdio.h>
#include "wbu_moon_tokenizer.h"
int main(int argc, char** argv) {
    wbu_tokenizer* t = NULL;
    if (wbu_tokenizer_load(&t, "cache_scratch/tok_vocab.tsv", "cache_scratch/tok_merges.txt")) { printf("LOAD FAIL\n"); return 1; }
    const char* tests[] = {"Describe this image", "The man is standing", "hello world", "a b c"};
    for (int i = 0; i < 4; i++) {
        int64_t ids[4096]; int n = wbu_tokenizer_encode(t, tests[i], ids, 4096);
        char dec[4096]; wbu_tokenizer_decode(t, ids, n, dec, sizeof(dec));
        printf("ENC[%d] n=%d ids:", i, n);
        for (int k = 0; k < (n>10?10:n); k++) printf(" %lld", (long long)ids[k]);
        printf(" | dec=[%s]\n", dec);
    }
    wbu_tokenizer_free(t);
    return 0;
}
