#include <stdio.h>
#include "wbu_moon_tokenizer.h"
int main(int argc, char** argv){
  setbuf(stdout,NULL); setbuf(stderr,NULL);
  wbu_tokenizer* t = NULL;
  if (wbu_tokenizer_load(&t, "cache_scratch/tok_vocab.tsv", "cache_scratch/tok_merges.txt")) return 1;
  const char* tests[] = {"Describe this image", "The man is standing", "hello world", "a b c"};
  for (int i = 0; i < 4; i++) {
    int64_t ids[4096]; int n = wbu_tokenizer_encode(t, tests[i], ids, 4096);
    printf("ENC n=%d:", n);
    for (int k = 0; k < n; k++) printf(" %lld", (long long)ids[k]);
    printf("\n");
  }
  wbu_tokenizer_free(t);
  return 0;
}
