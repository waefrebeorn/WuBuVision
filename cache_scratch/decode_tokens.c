#include <stdio.h>
#include "wbu_moon_tokenizer.h"
int main(int argc,char**argv){
    wbu_tokenizer* tok;
    if(wbu_tokenizer_load(&tok,"cache_scratch/tok_vocab.tsv","cache_scratch/tok_merges.txt")){printf("tokload fail\n");return 1;}
    int64_t ids[]={1878,13,2501,1031,861,265,1,272,1031,9313,272,1031};
    char out[8192];
    wbu_tokenizer_decode(tok, ids, 12, out, sizeof(out));
    printf("DECODED(12): [%s]\n", out);
    int64_t first7[]={1878,13,2501,1031,861,265,1};
    char out2[8192];
    wbu_tokenizer_decode(tok, first7, 7, out2, sizeof(out2));
    printf("DECODED(7):  [%s]\n", out2);
    return 0;
}
