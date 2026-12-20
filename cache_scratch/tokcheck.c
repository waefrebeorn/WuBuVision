#include <stdio.h>
#include "wbu_moon_tokenizer.h"
int main(){
    wbu_tokenizer* tok=NULL;
    if(wbu_tokenizer_load(&tok,"cache_scratch/tok_vocab.tsv","cache_scratch/tok_merges.txt")) return 1;
    int64_t ids[64]; int n = wbu_tokenizer_encode(tok, "Describe this image", ids, 64);
    printf("C11 question ids (%d):", n);
    for(int i=0;i<n;i++) printf(" %lld", (long long)ids[i]);
    printf("\n");
    return 0;
}
