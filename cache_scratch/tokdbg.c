#include <stdio.h>
#include "wbu_moon_tokenizer.h"
int main(int argc, char** argv){
  setbuf(stdout,NULL); setbuf(stderr,NULL);
  fprintf(stderr,"A start\n");
  wbu_tokenizer* t = NULL;
  int r = wbu_tokenizer_load(&t, "cache_scratch/tok_vocab.tsv", "cache_scratch/tok_merges.txt");
  fprintf(stderr,"B load r=%d t=%p\n", r, (void*)t);
  if(r) return 1;
  int64_t ids[4096]; int n = wbu_tokenizer_encode(t, "Describe this image", ids, 4096);
  fprintf(stderr,"C n=%d ids0=%lld ids1=%lld\n", n, (long long)ids[0], n>1?(long long)ids[1]:0);
  char dec[4096]; wbu_tokenizer_decode(t, ids, n, dec, sizeof(dec));
  fprintf(stderr,"D dec=[%s]\n", dec);
  wbu_tokenizer_free(t);
  return 0;
}
