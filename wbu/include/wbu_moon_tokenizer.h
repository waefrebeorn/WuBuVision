#ifndef WBU_MOON_TOKENIZER_H
#define WBU_MOON_TOKENIZER_H
#include <stdint.h>
#include <stddef.h>
/* Byte-level (GPT-2/CodeGen style) BPE tokenizer, loaded from tok_vocab.tsv (id\tTOKEN)
 * and tok_merges.txt (a_id\tb_id, ranked order). */
typedef struct wbu_tokenizer wbu_tokenizer;
int  wbu_tokenizer_load(wbu_tokenizer** out, const char* vocab_path, const char* merges_path);
int  wbu_tokenizer_encode(wbu_tokenizer* t, const char* text, int64_t* ids, int max_ids);
int  wbu_tokenizer_decode(wbu_tokenizer* t, const int64_t* ids, int n, char* out, int out_cap);
void wbu_tokenizer_free(wbu_tokenizer* t);
#endif
