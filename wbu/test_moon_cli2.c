/* test_moon_cli2.c — moon describe via PRE-QUANTIZED int8 HF decoder (Heliosoph,
 * 1.32GB, accurate static) + KV cache + vision injection. Raw ORT api (modular
 * run_multi wrapper was erroring; raw proven working in ort_diag). Shrinks the
 * 5.25GB fp32 local LLM2 to ~1.3GB and decodes fast. Token embed = weight-tied
 * lm_head (extracted to embed_tokens.bin). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <windows.h>
#include "wbu_moon_tokenizer.h"
#include "onnxruntime_c_api.h"

#define LLM_DIM 2048
#define VOCAB 51200
#define EMB 729
#define NLAY 24
#define NHEAD 32
#define HDIM 64
#define MAXNEW 64
#define EOS 50256

static const OrtApi* ORT = NULL;
static const int64_t prefix[8] = {27, 9060, 29, 198, 198, 24361, 25, 22};

static float* load_bin(const char* path, size_t n){
    FILE* f = fopen(path,"rb"); if(!f) return NULL;
    float* p = (float*)malloc(n*sizeof(float));
    if(fread(p, sizeof(float), n, f)!=n){ fclose(f); free(p); return NULL; }
    fclose(f); return p;
}
static OrtValue* mk_tensor(OrtMemoryInfo* mi, void* data, size_t nbytes, const int64_t* shape, int ndim, int is_int64){
    OrtValue* v=NULL;
    ORT->CreateTensorWithDataAsOrtValue(mi, data, nbytes, shape, ndim,
        is_int64?ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v);
    return v;
}

int main(int argc,char**argv){
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    if(argc<3){ fprintf(stderr,"usage: %s <image> <question> [emb.bin] [embed_tokens.bin] [llm_int8.onnx] [vocab.tsv] [merges.txt]\n",argv[0]); return 2; }
    const char* img = argv[1];
    const char* question = argv[2];
    const char* emb_path = argc>3?argv[3]:"cache_scratch/emb.bin";
    const char* emb_tok  = argc>4?argv[4]:"cache_scratch/embed_tokens.bin";
    const char* llm      = argc>5?argv[5]:"cache_scratch/decoder_int8.onnx";
    const char* vocab    = argc>6?argv[6]:"cache_scratch/tok_vocab.tsv";
    const char* merges   = argc>7?argv[7]:"cache_scratch/tok_merges.txt";

    wbu_tokenizer* tok=NULL;
    if(wbu_tokenizer_load(&tok, vocab, merges)){ fprintf(stderr,"tok load fail\n"); return 1; }
    ORT = OrtGetApiBase()->GetApi(ORT_API_VERSION);

    float* vision = load_bin(emb_path, (size_t)EMB*LLM_DIM);
    float* embtok = load_bin(emb_tok, (size_t)VOCAB*LLM_DIM);
    if(!vision||!embtok){ fprintf(stderr,"embed load fail\n"); return 1; }

    int64_t qids[4096]; int qlen = wbu_tokenizer_encode(tok, question, qids, 4096);
    int64_t init_ids[8+4096];
    for(int i=0;i<8;i++) init_ids[i]=prefix[i];
    for(int i=0;i<qlen;i++) init_ids[8+i]=qids[i];
    int init_len = 8+qlen;
    printf("[tok] vision=%d text=%d first_seq=%d\n", EMB, init_len, EMB+init_len);

    OrtEnv* env=NULL; OrtSessionOptions* opts=NULL; OrtSession* sess=NULL;
    ORT->CreateEnv((OrtLoggingLevel)3,"moon2",&env);
    ORT->CreateSessionOptions(&opts);
    wchar_t wp[1024]; mbstowcs(wp, llm, 1023); wp[1023]=0;
    if(ORT->CreateSession(env,wp,opts,&sess)){ fprintf(stderr,"session load fail\n"); return 1; }
    OrtMemoryInfo* mi=NULL; ORT->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mi);

    float* kv_key[NLAY]; float* kv_val[NLAY];
    int kv_len = 0;
    char pkn[NLAY][64], pvn[NLAY][64], psk[NLAY][64], psv[NLAY][64];
    for(int l=0;l<NLAY;l++){
        snprintf(pkn[l],64,"past_key_values.%d.key",l);
        snprintf(pvn[l],64,"past_key_values.%d.value",l);
        snprintf(psk[l],64,"present.%d.key",l);
        snprintf(psv[l],64,"present.%d.value",l);
    }

    /* ---- FIRST PASS: [bos(27), vision(EMB), text=prefix[1:]+question] — correct moondream2 order ---- */
    int first_seq = 1 + EMB + (init_len-1);
    float* first_in = (float*)malloc((size_t)first_seq*LLM_DIM*sizeof(float));
    memcpy(first_in, embtok + (size_t)prefix[0]*LLM_DIM, LLM_DIM*sizeof(float)); /* bos 27 at front */
    memcpy(first_in + LLM_DIM, vision, (size_t)EMB*LLM_DIM*sizeof(float));        /* vision after bos */
    if(getenv("ZERO_VISION")) memset(first_in + LLM_DIM, 0, (size_t)EMB*LLM_DIM*sizeof(float));
    for(int t=1;t<init_len;t++)  /* text = prefix[1:] + question, after vision */
        memcpy(first_in + (size_t)(EMB+1+t-1)*LLM_DIM, embtok + (size_t)init_ids[t]*LLM_DIM, LLM_DIM*sizeof(float));
    if(getenv("DUMP_IN")){
        FILE* df=fopen("first_in.bin","wb"); fwrite(first_in, sizeof(float), (size_t)first_seq*LLM_DIM, df); fclose(df);
        FILE* df2=fopen("first_ids.txt","w"); for(int t=0;t<first_seq;t++){ if(t<1) fprintf(df2,"%d ",prefix[0]); else if(t<=EMB) fprintf(df2,"V "); else fprintf(df2,"%d ",init_ids[t-1]); } fprintf(df2,"\n"); fclose(df2);
        printf("[dump] first_in.bin %d floats\n", first_seq*LLM_DIM);
    }

    int64_t ishape1[3]={1, first_seq, LLM_DIM};
    OrtValue* v_in=mk_tensor(mi, first_in, (size_t)first_seq*LLM_DIM*sizeof(float), ishape1,3,0);
    int64_t* am = (int64_t*)malloc(sizeof(int64_t)*first_seq); for(int i=0;i<first_seq;i++) am[i]=1;
    int64_t amshape[2]={1, first_seq};
    OrtValue* v_am=mk_tensor(mi, am, sizeof(int64_t)*first_seq, amshape,2,1);
    int64_t* pid = (int64_t*)malloc(sizeof(int64_t)*first_seq); for(int i=0;i<first_seq;i++) pid[i]=i;
    int64_t pidshape[2]={1, first_seq};
    OrtValue* v_pid=mk_tensor(mi, pid, sizeof(int64_t)*first_seq, pidshape,2,1);

    int64_t kshape0[4]={1, NHEAD, 0, HDIM};
    float* z0 = (float*)calloc(1, sizeof(float));
    const char* in_f[3+NLAY*2]; const OrtValue* in_fv[3+NLAY*2]; int nf=0;
    in_f[nf]="inputs_embeds"; in_fv[nf]=v_in; nf++;
    in_f[nf]="attention_mask"; in_fv[nf]=v_am; nf++;
    in_f[nf]="position_ids"; in_fv[nf]=v_pid; nf++;
    for(int l=0;l<NLAY;l++){
        OrtValue* vk=mk_tensor(mi, z0, 0, kshape0,4,0); in_f[nf]=pkn[l]; in_fv[nf]=vk; nf++;
        OrtValue* vv=mk_tensor(mi, z0, 0, kshape0,4,0); in_f[nf]=pvn[l]; in_fv[nf]=vv; nf++;
    }
    int64_t lshape[3]={1, first_seq, VOCAB};
    float* logits = (float*)malloc((size_t)first_seq*VOCAB*sizeof(float));
    OrtValue* v_logits=mk_tensor(mi, logits, (size_t)first_seq*VOCAB*sizeof(float), lshape,3,0);
    float* pres_key[NLAY]; float* pres_val[NLAY];
    const char* out_f[1+NLAY*2]; OrtValue* out_fv[1+NLAY*2]; int nof=0;
    out_f[nof]="logits"; out_fv[nof]=v_logits; nof++;
    int64_t pshape[4]={1, NHEAD, first_seq, HDIM};
    for(int l=0;l<NLAY;l++){
        pres_key[l]=(float*)malloc((size_t)NHEAD*first_seq*HDIM*sizeof(float));
        pres_val[l]=(float*)malloc((size_t)NHEAD*first_seq*HDIM*sizeof(float));
        OrtValue* pk=mk_tensor(mi, pres_key[l], (size_t)NHEAD*first_seq*HDIM*sizeof(float), pshape,4,0);
        out_f[nof]=psk[l]; out_fv[nof]=pk; nof++;
        OrtValue* pv=mk_tensor(mi, pres_val[l], (size_t)NHEAD*first_seq*HDIM*sizeof(float), pshape,4,0);
        out_f[nof]=psv[l]; out_fv[nof]=pv; nof++;
    }
    int64_t cur[4096]; int clen; int64_t next; OrtStatus* st; float best;
    if(0){ /* INCR_BOOT removed: the int8 incremental path needs FULL position_ids; bootstrapping one-token-at-a-time hangs. Normal prefill (else) is the default. */
        /* Build the prompt KV INCREMENTALLY (token by token from empty) — the int8 model is not
           prefill/incremental-consistent, so bootstrapping incrementally keeps the KV on the
           incremental path the decode loop uses. Then decode incrementally from there. */
        float* bk_k[NLAY]; float* bk_v[NLAY];
        for(int l=0;l<NLAY;l++){ bk_k[l]=(float*)calloc(1,sizeof(float)); bk_v[l]=(float*)calloc(1,sizeof(float)); }
        int bklens=0; float* lastlog=NULL;
        for(int t=0;t<first_seq;t++){
            float* one=(float*)malloc(LLM_DIM*sizeof(float));
            if(t<EMB) memcpy(one, vision+(size_t)t*LLM_DIM, LLM_DIM*sizeof(float));
            else memcpy(one, embtok+(size_t)init_ids[t-EMB]*LLM_DIM, LLM_DIM*sizeof(float));
            int64_t ish[3]={1,1,LLM_DIM};
            OrtValue* vi=mk_tensor(mi, one, LLM_DIM*sizeof(float), ish,3,0);
            int64_t ml=bklens+1;
            int64_t* am=(int64_t*)malloc(sizeof(int64_t)*ml); for(int i=0;i<ml;i++) am[i]=1;
            int64_t amsh[2]={1,ml};
            OrtValue* vam=mk_tensor(mi, am, sizeof(int64_t)*ml, amsh,2,1);
            int64_t pb[1]={t}; int64_t pbsh[2]={1,1};
            OrtValue* vpb=mk_tensor(mi, pb, sizeof(int64_t), pbsh,2,1);
            const char* in2[3+NLAY*2]; const OrtValue* in2v[3+NLAY*2]; int n2=0;
            in2[n2]="inputs_embeds"; in2v[n2]=vi; n2++;
            in2[n2]="attention_mask"; in2v[n2]=vam; n2++;
            in2[n2]="position_ids"; in2v[n2]=vpb; n2++;
            for(int l=0;l<NLAY;l++){
                int64_t psh[4]={1,NHEAD,bklens,HDIM};
                OrtValue* vk=mk_tensor(mi, bk_k[l], (size_t)NHEAD*bklens*HDIM*sizeof(float), psh,4,0); in2[n2]=pkn[l]; in2v[n2]=vk; n2++;
                OrtValue* vv=mk_tensor(mi, bk_v[l], (size_t)NHEAD*bklens*HDIM*sizeof(float), psh,4,0); in2[n2]=pvn[l]; in2v[n2]=vv; n2++;
            }
            int64_t lsh[3]={1,1,VOCAB};
            float* logb=(float*)malloc(VOCAB*sizeof(float));
            OrtValue* vl=mk_tensor(mi, logb, VOCAB*sizeof(float), lsh,3,0);
            float* npk[NLAY]; float* npv[NLAY];
            const char* out2[1+NLAY*2]; OrtValue* out2v[1+NLAY*2]; int no2=0;
            out2[no2]="logits"; out2v[no2]=vl; no2++;
            int64_t psbz[4]={1,NHEAD,bklens+1,HDIM};
            for(int l=0;l<NLAY;l++){
                npk[l]=(float*)malloc((size_t)NHEAD*(bklens+1)*HDIM*sizeof(float));
                npv[l]=(float*)malloc((size_t)NHEAD*(bklens+1)*HDIM*sizeof(float));
                OrtValue* pk=mk_tensor(mi, npk[l], (size_t)NHEAD*(bklens+1)*HDIM*sizeof(float), psbz,4,0); out2[no2]=psk[l]; out2v[no2]=pk; no2++;
                OrtValue* pv=mk_tensor(mi, npv[l], (size_t)NHEAD*(bklens+1)*HDIM*sizeof(float), psbz,4,0); out2[no2]=psv[l]; out2v[no2]=pv; no2++;
            }
            OrtStatus* bst=ORT->Run(sess,NULL,in2,in2v,n2,out2,no2,out2v);
            if(bst){ fprintf(stderr,"BOOT fail %s\n", ORT->GetErrorMessage(bst)); ORT->ReleaseStatus(bst); return 1; }
            for(int l=0;l<NLAY;l++){ free(bk_k[l]); free(bk_v[l]); bk_k[l]=npk[l]; bk_v[l]=npv[l]; }
            bklens++; lastlog=logb; free(one); free(am);
        }
        for(int l=0;l<NLAY;l++){ kv_key[l]=bk_k[l]; kv_val[l]=bk_v[l]; }
        kv_len=bklens;
        next=0; best=lastlog[0];
        for(int v=1;v<VOCAB;v++) if(lastlog[v]>best){best=lastlog[v];next=v;}
        printf("  [INCR_BOOT] step0 next=%lld (%.3f) kv_len=%d\n",(long long)next,best,kv_len);
        for(int i=0;i<init_len;i++) cur[i]=init_ids[i]; cur[init_len]=next;
        clen = init_len+1;
        if(next==EOS){ printf("\nANSWER: \n"); return 0; }
    } else {
    st = ORT->Run(sess,NULL,in_f,in_fv,nf,out_f,nof,out_fv);
    if(st != NULL){ fprintf(stderr,"first run fail: %s\n", ORT->GetErrorMessage(st)); ORT->ReleaseStatus(st); return 1; }
    for(int l=0;l<NLAY;l++){ kv_key[l]=pres_key[l]; kv_val[l]=pres_val[l]; }
    kv_len = first_seq;
    float* last = logits + (size_t)(first_seq-1)*VOCAB;
    next=0; best=last[0];
    for(int v=1;v<VOCAB;v++) if(last[v]>best){best=last[v];next=v;}
    printf("  step0 next=%lld (%.3f)\n",(long long)next,best);

    for(int i=0;i<init_len;i++) cur[i]=init_ids[i]; cur[init_len]=next;
    clen = init_len+1;
    if(next==EOS){ printf("\nANSWER: \n"); return 0; }
    }

    if(getenv("NO_KV")){
        /* decisive isolation: recompute FULL sequence each step, no KV cache */
        printf("[NO_KV] entering full-recompute loop\n"); fflush(stdout);
        for(int step=1; step<MAXNEW && next!=EOS; step++){
            int seqlen = clen;
            printf("[NO_KV] step %d seqlen=%d clen=%d init_len=%d\n", step, seqlen, clen, init_len); fflush(stdout);
            float* full = (float*)malloc((size_t)(seqlen+EMB)*LLM_DIM*sizeof(float));
            memcpy(full, vision, (size_t)EMB*LLM_DIM*sizeof(float));
            for(int t=0;t<init_len;t++)
                memcpy(full + (size_t)(EMB+t)*LLM_DIM, embtok + (size_t)cur[t]*LLM_DIM, LLM_DIM*sizeof(float));
            for(int t=init_len;t<seqlen;t++)
                memcpy(full + (size_t)(EMB+t)*LLM_DIM, embtok + (size_t)cur[t]*LLM_DIM, LLM_DIM*sizeof(float));
            int64_t ishape[3]={1, seqlen+EMB, LLM_DIM};
            OrtValue* v_in=mk_tensor(mi, full, (size_t)(seqlen+EMB)*LLM_DIM*sizeof(float), ishape,3,0);
            int64_t full_len = seqlen+EMB;
            int64_t* am=(int64_t*)malloc(sizeof(int64_t)*full_len); for(int i=0;i<full_len;i++) am[i]=1;
            int64_t amshape[2]={1, full_len};
            OrtValue* v_am=mk_tensor(mi, am, sizeof(int64_t)*full_len, amshape,2,1);
            int64_t* pid=(int64_t*)malloc(sizeof(int64_t)*full_len); for(int i=0;i<full_len;i++) pid[i]=i;
            int64_t pidshape[2]={1, full_len};
            OrtValue* v_pid=mk_tensor(mi, pid, sizeof(int64_t)*full_len, pidshape,2,1);
            const char* in2[3+NLAY*2]; const OrtValue* in2v[3+NLAY*2]; int n2=0;
            in2[n2]="inputs_embeds"; in2v[n2]=v_in; n2++;
            in2[n2]="attention_mask"; in2v[n2]=v_am; n2++;
            in2[n2]="position_ids"; in2v[n2]=v_pid; n2++;
            for(int l=0;l<NLAY;l++){ OrtValue* vk=mk_tensor(mi,z0,0,kshape0,4,0); in2[n2]=pkn[l]; in2v[n2]=vk; n2++; OrtValue* vv=mk_tensor(mi,z0,0,kshape0,4,0); in2[n2]=pvn[l]; in2v[n2]=vv; n2++; }
            int64_t lshape[3]={1, seqlen+EMB, VOCAB};
            float* logits2=(float*)malloc((size_t)(seqlen+EMB)*VOCAB*sizeof(float));
            OrtValue* v_logits2=mk_tensor(mi, logits2, (size_t)(seqlen+EMB)*VOCAB*sizeof(float), lshape,3,0);
            const char* out2[1]; OrtValue* out2v[1]; int no2=0;
            out2[no2]="logits"; out2v[no2]=v_logits2; no2++;
            st = ORT->Run(sess,NULL,in2,in2v,n2,out2,no2,out2v);
            if(st != NULL){ fprintf(stderr,"NO_KV step %d run fail: %s\n", step, ORT->GetErrorMessage(st)); ORT->ReleaseStatus(st); break; }
            float* l2 = logits2 + (size_t)(seqlen-1)*VOCAB;
            int64_t nxt=0; float b2=l2[0];
            for(int v=1;v<VOCAB;v++) if(l2[v]>b2){b2=l2[v];nxt=v;}
            printf("  NO_KV step %d next=%lld (%.3f)\n", step, (long long)nxt, b2);
            cur[clen++]=nxt; next=nxt;
            free(logits2); free(full); free(am); free(pid);
            if(nxt==EOS) break;
        }
        int64_t text_ids[4096]; int tl=0;
        for(int i=0;i<clen;i++) text_ids[tl++]=cur[i];
        int64_t gen_ids[4096]; int gl=0;
        for(int i=init_len;i<clen;i++) gen_ids[gl++]=cur[i];
        char gen[8192]; wbu_tokenizer_decode(tok, gen_ids, gl, gen, sizeof(gen));
        printf("\nGENERATED_ONLY: [%s]\n", gen);
        char text[8192];
        wbu_tokenizer_decode(tok, text_ids, tl, text, sizeof(text));
        printf("ANSWER: %s\n", text);
        return 0;
    }

    for(int step=1; step<MAXNEW && next!=EOS; step++){
        int seqlen = clen;
        int full_len = EMB + seqlen;
        float* full = (float*)malloc((size_t)full_len*LLM_DIM*sizeof(float));
        memcpy(full, embtok + (size_t)cur[0]*LLM_DIM, LLM_DIM*sizeof(float));
        memcpy(full + LLM_DIM, vision, EMB*LLM_DIM*sizeof(float));
        for(int t=1;t<seqlen;t++)
            memcpy(full + (size_t)(EMB+1+(t-1))*LLM_DIM, embtok + (size_t)cur[t]*LLM_DIM, LLM_DIM*sizeof(float));
        int64_t ishape[3]={1, full_len, LLM_DIM};
        OrtValue* v_in=mk_tensor(mi, full, (size_t)full_len*LLM_DIM*sizeof(float), ishape,3,0);
        int64_t* am2=(int64_t*)malloc(sizeof(int64_t)*full_len); for(int i=0;i<full_len;i++) am2[i]=1;
        int64_t amshape2[2]={1, full_len};
        OrtValue* v_am2=mk_tensor(mi, am2, sizeof(int64_t)*full_len, amshape2,2,1);
        int64_t* pidbuf=(int64_t*)malloc(sizeof(int64_t)*full_len); for(int i=0;i<full_len;i++) pidbuf[i]=i;
        int64_t pidshape2[2]={1, full_len};
        OrtValue* v_pid2=mk_tensor(mi, pidbuf, sizeof(int64_t)*full_len, pidshape2,2,1);
        const char* in2[3+NLAY*2]; const OrtValue* in2v[3+NLAY*2]; int n2=0;
        in2[n2]="inputs_embeds"; in2v[n2]=v_in; n2++;
        in2[n2]="attention_mask"; in2v[n2]=v_am2; n2++;
        in2[n2]="position_ids"; in2v[n2]=v_pid2; n2++;
        for(int l=0;l<NLAY;l++){
            int64_t pshape2[4]={1, NHEAD, 0, HDIM};
            OrtValue* vk=mk_tensor(mi, z0, 0, pshape2,4,0); in2[n2]=pkn[l]; in2v[n2]=vk; n2++;
            OrtValue* vv=mk_tensor(mi, z0, 0, pshape2,4,0); in2[n2]=pvn[l]; in2v[n2]=vv; n2++;
        }
        int64_t lshape2[3]={1, full_len, VOCAB};
        float* logits2 = (float*)malloc((size_t)full_len*VOCAB*sizeof(float));
        OrtValue* v_logits2=mk_tensor(mi, logits2, (size_t)full_len*VOCAB*sizeof(float), lshape2,3,0);
        const char* out2[1]; OrtValue* out2v[1]; int no2=0;
        out2[no2]="logits"; out2v[no2]=v_logits2; no2++;
        st = ORT->Run(sess,NULL,in2,in2v,n2,out2,no2,out2v);
        if(st != NULL){ fprintf(stderr,"step %d run fail: %s\n", step, ORT->GetErrorMessage(st)); ORT->ReleaseStatus(st); break; }
        float* l2 = logits2 + (size_t)(full_len-1)*VOCAB;
        int64_t nxt=0; float b2=l2[0];
        for(int v=1;v<VOCAB;v++) if(l2[v]>b2){b2=l2[v];nxt=v;}
        printf("  step %d next=%lld (%.3f) [full recompute correct order]\n", step, (long long)nxt, b2); fflush(stdout);
        cur[clen++]=nxt;
        if(nxt==EOS){ next=nxt; break; }
        next=nxt;
        free(full); free(am2); free(pidbuf); free(logits2);
    }
    int64_t gen_ids[4096]; int gl=0;
    for(int i=init_len;i<clen;i++) gen_ids[gl++]=cur[i];
    char gen[8192];
    wbu_tokenizer_decode(tok, gen_ids, gl, gen, sizeof(gen));
    printf("\nGENERATED_ONLY: [%s]\n", gen);
    int64_t text_ids[4096]; int tl=0;
    for(int i=0;i<init_len;i++) text_ids[tl++]=init_ids[i];
    for(int i=init_len;i<clen;i++) text_ids[tl++]=cur[i];
    char text[8192];
    /* full decode only (no prompt-only debug — that path crashed) */
    printf("[dbg] tl=%d init_len=%d clen=%d genlen=%d\n", tl, init_len, clen, gl);
    char t16[512]; wbu_tokenizer_decode(tok, text_ids, init_len, t16, sizeof(t16));
    printf("[dbg] prompt(16) decode: [%s]\n", t16);
    char tq[512]; wbu_tokenizer_decode(tok, text_ids+init_len-8, 8, tq, sizeof(tq));
    printf("[dbg] question-ids-only decode: [%s]\n", tq);
    /* fresh encode of the argv question, compare ids */
    int64_t chk[256]; int cl2 = wbu_tokenizer_encode(tok, question, chk, 256);
    printf("[dbg] fresh encode len=%d ids:", cl2); for(int i=0;i<cl2 && i<12;i++) printf(" %lld",(long long)chk[i]); printf("\n");
    char t20[512]; wbu_tokenizer_decode(tok, text_ids, init_len+4, t20, sizeof(t20));
    printf("[dbg] prompt+4 decode: [%s]\n", t20);
    wbu_tokenizer_decode(tok, gen_ids, gl, text, sizeof(text));
    printf("\nANSWER: %s\n", text);
    return 0;
}