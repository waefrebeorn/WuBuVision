#include <stdio.h>
#include <string.h>
#include "wbu_moon_tokenizer.h"
int main(int argc, char** argv){
  wbu_tokenizer* t = NULL;
  if (wbu_tokenizer_load(&t, "cache_scratch/tok_vocab.tsv", "cache_scratch/tok_merges.txt")) return 1;
  const char* tests[] = {"Describe this image", "The man is standing", "hello world", "Cleveland is a city", "cafeño <|endoftext|>"};
  int fail = 0;
  for (int i = 0; i < 5; i++) {
    int64_t ids[4096]; int n = wbu_tokenizer_encode(t, tests[i], ids, 4096);
    char dec[8192]; wbu_tokenizer_decode(t, ids, n, dec, sizeof(dec));
    int ok = (strcmp(dec, tests[i])==0);
    printf("RT %s: n=%d dec=[%s] %s\n", ok?"OK":"FAIL", n, dec, ok?"":"<<MISMATCH>>");
    if(!ok) fail++;
  }
  wbu_tokenizer_free(t);
  return fail? 2 : 0;
}
