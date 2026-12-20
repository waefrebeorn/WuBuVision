#include "wbu_moon_tokenizer.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* GPT-2 byte encoder/decoder. c2b is indexed by unicode codepoint (0..511); b2c byte->codepoint. */
static void build_byte_maps(int b2c[256], int c2b[512]) {
    int bs[256], cs[256], n = 0, k = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (printable) { bs[k] = b; cs[k] = b; k++; }
    }
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (!printable) { bs[k] = b; cs[k] = 256 + n; n++; k++; }
    }
    for (int i = 0; i < 256; i++) { b2c[bs[i]] = cs[i]; c2b[cs[i]] = bs[i]; }
    for (int i = 0; i < 512; i++) if (c2b[i] == 0 && i != 0) {} /* noop */
    /* ensure zero codepoints unset */
    for (int i = 0; i < 512; i++) if (c2b[i]==0 && i>0) {} 
}
/* decode a UTF-8 string into codepoints */
static int utf8_to_cps(const char* s, int* cps, int max) {
    int n = 0; const unsigned char* p = (const unsigned char*)s;
    while (*p && n < max) {
        unsigned char c = *p; int len; unsigned int cp;
        if (c < 0x80) { len = 1; cp = c; }
        else if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
        else { p++; continue; }
        if (p + len > (const unsigned char*)s + strlen(s)) break;
        int ok = 1;
        for (int k = 1; k < len; k++) { if ((p[k] & 0xC0) != 0x80) { ok = 0; break; } cp = (cp<<6)|(p[k]&0x3F); }
        if (!ok) { p++; continue; }
        cps[n++] = (int)cp; p += len;
    }
    return n;
}

struct wbu_tokenizer {
    int vocab_size;
    char** id2str;        /* id -> token string (byte-level chars) */
    int64_t* str2id;      /* simple: we build a hash */
    /* hash map string->id */
    char** hk_keys; int64_t* hk_vals; int hk_cap;
    int64_t byte2id[256];
    /* merges: arrays */
    int* m_a; int* m_b; int64_t* m_out; int nm;
    int64_t pad_id; int64_t eos_id;
};

static uint64_t hash_str(const char* s) {
    uint64_t h = 1469598103934665603ULL;
    for (const char* p = s; *p; p++) { h ^= (unsigned char)*p; h *= 1099511628211ULL; }
    return h;
}
static int hk_get(struct wbu_tokenizer* t, const char* s, int64_t* val) {
    uint64_t h = hash_str(s) & (t->hk_cap - 1);
    for (int i = 0; i < 16; i++) {
        int idx = (int)((h + i) & (t->hk_cap - 1));
        if (!t->hk_keys[idx]) return 0;
        if (strcmp(t->hk_keys[idx], s) == 0) { if (val) *val = t->hk_vals[idx]; return 1; }
        if (t->hk_keys[idx][0] == 0) return 0;
    }
    return 0;
}
static void hk_put(struct wbu_tokenizer* t, const char* s, int64_t id) {
    uint64_t h = hash_str(s) & (t->hk_cap - 1);
    for (int i = 0; i < 64; i++) {
        int idx = (int)((h + i) & (t->hk_cap - 1));
        if (!t->hk_keys[idx] || t->hk_keys[idx][0] == 0) {
            t->hk_keys[idx] = strdup(s); t->hk_vals[idx] = id; return;
        }
        if (strcmp(t->hk_keys[idx], s) == 0) { t->hk_vals[idx] = id; return; }
    }
}

int wbu_tokenizer_load(wbu_tokenizer** out_ptr, const char* vocab_path, const char* merges_path) {
    *out_ptr = NULL;
    FILE* f = fopen(vocab_path, "r");
    if (!f) return 1;
    wbu_tokenizer* t = calloc(1, sizeof(*t));
    if (!t) { fclose(f); return 1; }
    t->id2str = calloc(1<<16, sizeof(char*));
    t->vocab_size = 1<<16;
    char line[8192];
    while (fgets(line, sizeof(line), f)) {
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = 0;
        char* tok = tab + 1;
        size_t l = strlen(tok);
        while (l > 0 && tok[l-1] == '\n') tok[--l] = 0;
        int id = atoi(line);
        if (id < 0) continue;
        if (id >= t->vocab_size) t->vocab_size = id + 1;
        if (id >= t->vocab_size + 1024) { t->vocab_size = id + 1024; t->id2str = realloc(t->id2str, t->vocab_size * sizeof(char*)); }
        t->id2str[id] = strdup(tok);
    }
    fclose(f);
    /* hash map capacity (power of 2 > 2x vocab) */
    t->hk_cap = 1; while (t->hk_cap < t->vocab_size * 2) t->hk_cap <<= 1;
    t->hk_keys = calloc(t->hk_cap, sizeof(char*));
    t->hk_vals = calloc(t->hk_cap, sizeof(int64_t));
    int b2c[256], c2b[512];
    build_byte_maps(b2c, c2b);
    for (int id = 0; id < t->vocab_size; id++) {
        if (!t->id2str[id]) continue;
        hk_put(t, t->id2str[id], id);
        /* decode token string to bytes via codepoints; if single byte, set byte2id */
        int cps[1024]; int nc = utf8_to_cps(t->id2str[id], cps, 1024);
        int64_t bytes[1024]; int nb = 0;
        for (int i = 0; i < nc && nb < 1024; i++) bytes[nb++] = c2b[cps[i]];
        if (nb == 1) t->byte2id[bytes[0]] = id;
    }
    /* loads */
    t->m_a = calloc(1<<20, sizeof(int)); t->m_b = calloc(1<<20, sizeof(int));
    t->m_out = calloc(1<<20, sizeof(int64_t));
    f = fopen(merges_path, "r");
    if (!f) { wbu_tokenizer_free(t); return 1; }
    int a, b; int64_t out;
    while (fscanf(f, "%d\t%d", &a, &b) == 2) {
        char ma[8192], mb[8192], mout[16384];
        strncpy(ma, t->id2str[a] ? t->id2str[a] : "", sizeof(ma)-1); ma[sizeof(ma)-1]=0;
        strncpy(mb, t->id2str[b] ? t->id2str[b] : "", sizeof(mb)-1); mb[sizeof(mb)-1]=0;
        strcpy(mout, ma); strcat(mout, mb);
        int64_t oid = -1; if (hk_get(t, mout, &oid)) { t->m_a[t->nm]=a; t->m_b[t->nm]=b; t->m_out[t->nm]=oid; t->nm++; }
    }
    fclose(f);
    t->eos_id = 50256;
    *out_ptr = t;
    return 0;
}

int wbu_tokenizer_encode(wbu_tokenizer* t, const char* text, int64_t* ids, int max_ids) {
    /* UTF-8 encode text to bytes, map each byte to token id, then apply merges by rank. */
    unsigned char bytes[65536]; int nbytes = 0;
    const unsigned char* u = (const unsigned char*)text;
    while (*u && nbytes < 65536) bytes[nbytes++] = *u++;
    if (nbytes == 0) return 0;
    int64_t seq[65536]; int n = 0;
    for (int i = 0; i < nbytes; i++) {
        int id = t->byte2id[bytes[i]];
        if (id == 0 && bytes[i] != 0) { /* undefined byte; fallback */ }
        seq[n++] = id;
    }
    if (n > max_ids) n = max_ids;
    /* apply merges in rank order, left-to-right non-overlapping per rank */
    for (int r = 0; r < t->nm && n >= 2; r++) {
        int a = t->m_a[r], b = t->m_b[r], out = t->m_out[r];
        int w = 0;
        for (int i = 0; i < n; i++) {
            if (i < n-1 && seq[i]==a && seq[i+1]==b) { seq[w++] = out; i++; }
            else seq[w++] = seq[i];
        }
        n = w;
        if (n < 2) break;
    }
    memcpy(ids, seq, n * sizeof(int64_t));
    return n;
}

int wbu_tokenizer_decode(wbu_tokenizer* t, const int64_t* ids, int n, char* out, int out_cap) {
    int b2c[256], c2b[512]; build_byte_maps(b2c, c2b);
    unsigned char* bytes = (unsigned char*)malloc(1<<20); if(!bytes) return -1; int nb = 0;
    for (int i = 0; i < n && nb < (1<<20); i++) {
        if (ids[i] < 0 || ids[i] >= t->vocab_size) continue;   /* bounds-guard: OOB id2str was crashing */
        const char* s = t->id2str[ids[i]];
        if (!s) continue;
        int cps[1024]; int nc = utf8_to_cps(s, cps, 1024);
        for (int k = 0; k < nc && nb < (1<<20); k++) bytes[nb++] = (unsigned char)c2b[cps[k]];
    }
    /* UTF-8 decode bytes to text */
    int o = 0;
    int i = 0;
    while (i < nb && o < out_cap - 1) {
        unsigned char c = bytes[i]; int len; unsigned int cp;
        if (c < 0x80) { len = 1; cp = c; }
        else if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
        else { i++; continue; }
        if (i + len > nb) break;
        int ok = 1;
        for (int k = 1; k < len; k++) { if ((bytes[i+k] & 0xC0) != 0x80) { ok = 0; break; } cp = (cp<<6) | (bytes[i+k] & 0x3F); }
        if (!ok) { i++; continue; }
        if (cp < 0x80) out[o++] = (char)cp;
        else if (cp < 0x800) { out[o++]=(char)(0xC0|(cp>>6)); out[o++]=(char)(0x80|(cp&0x3F)); }
        else if (cp < 0x10000) { out[o++]=(char)(0xE0|(cp>>12)); out[o++]=(char)(0x80|((cp>>6)&0x3F)); out[o++]=(char)(0x80|(cp&0x3F)); }
        else { out[o++]=(char)(0xF0|(cp>>18)); out[o++]=(char)(0x80|((cp>>12)&0x3F)); out[o++]=(char)(0x80|((cp>>6)&0x3F)); out[o++]=(char)(0x80|(cp&0x3F)); }
        i += len;
    }
    out[o] = 0;
    free(bytes);
    return o;
}

void wbu_tokenizer_free(wbu_tokenizer* t) {
    if (!t) return;
    for (int i = 0; i < t->vocab_size; i++) free(t->id2str[i]);
    free(t->id2str); free(t->hk_keys); free(t->hk_vals);
    free(t->m_a); free(t->m_b); free(t->m_out);
    free(t);
}
