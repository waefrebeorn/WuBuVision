/* test/test_harness.h: shared Ort C API test boilerplate (opaque, minimal includes, C11).
 * The test_min*.c monoliths are split into this harness + modular test cases. */
#ifndef TEST_HARNESS_H
#define TEST_HARNESS_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wbu_ort.h>

/* create a session from a model path (wide) with pre-allocated output buffers */
typedef struct {
    wbu_ort_env* env;
    wbu_ort_session_options* opts;
    wbu_ort_session* session;
} test_session;

static int test_session_open(test_session* ts, const wchar_t* model){
    if(wbu_ort_create_env(&ts->env)!=WBU_ORT_OK) return 0;
    if(wbu_ort_create_options(&ts->opts)!=WBU_ORT_OK){ wbu_ort_release_env(ts->env); return 0; }
    if(wbu_ort_create_session(ts->env, model, ts->opts, &ts->session)!=WBU_ORT_OK){
        wbu_ort_release_options(ts->opts); wbu_ort_release_env(ts->env); return 0;
    }
    return 1;
}
static void test_session_close(test_session* ts){
    if(ts->session) wbu_ort_release_session(ts->session);
    if(ts->opts) wbu_ort_release_options(ts->opts);
    if(ts->env) wbu_ort_release_env(ts->env);
}
/* run with pre-allocated output buffers (works where NULL-output crashes) */
static int test_run_prealloc(test_session* ts, const char* input_name, const void* in, size_t inbytes,
                            const int64_t* ishape, int idim, float* out, size_t outbytes,
                            const int64_t* oshape, int odim, const char* const* outnames, int nout){
    wbu_ort_memory_info* mi=NULL; wbu_ort_value* in_t=NULL; wbu_ort_value* out_t=NULL;
    if(wbu_ort_create_memory_info(&mi)!=WBU_ORT_OK) return 0;
    if(wbu_ort_create_tensor(mi, (void*)in, inbytes, ishape, idim, 1, &in_t)!=WBU_ORT_OK){ wbu_ort_release_memory_info(mi); return 0; }
    if(wbu_ort_create_tensor(mi, (void*)out, outbytes, oshape, odim, 1, &out_t)!=WBU_ORT_OK){ wbu_ort_release_value(in_t); wbu_ort_release_memory_info(mi); return 0; }
    wbu_ort_value* outarr[1]={out_t};
    int ok = (wbu_ort_run(ts->session, input_name, in_t, outnames, nout, outarr)==WBU_ORT_OK);
    wbu_ort_release_value(out_t); wbu_ort_release_value(in_t); wbu_ort_release_memory_info(mi);
    return ok;
}
#endif
