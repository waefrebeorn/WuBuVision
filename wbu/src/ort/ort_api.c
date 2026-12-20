/* wbu_ort: opaque wrappers over the ONNX Runtime C API.
 * onnxruntime_c_api.h is included ONLY in this translation unit; callers of
 * wbu_ort.h never see it. OrtGetApiBase is the one named export; the OrtApi
 * vtable (ordinal-backed) is reached via base->GetApi(ORT_API_VERSION). */
#include "wbu_ort.h"
#include <stdlib.h>
#include <string.h>
#include <onnxruntime_c_api.h>

struct wbu_ort_env { const OrtApi* api; OrtEnv* env; };
struct wbu_ort_session_options { const OrtApi* api; OrtSessionOptions* opts; };
struct wbu_ort_session { const OrtApi* api; OrtSession* session; };
struct wbu_ort_memory_info { const OrtApi* api; OrtMemoryInfo* mi; };
struct wbu_ort_value { const OrtApi* api; OrtValue* value; };

static const OrtApi* g_api = NULL;
static int ensure_api(void){
    if(g_api) return 0;
    const OrtApiBase* base = OrtGetApiBase();
    if(!base) return 1;
    g_api = base->GetApi(ORT_API_VERSION);
    return g_api ? 0 : 1;
}

wbu_ort_status wbu_ort_create_env(wbu_ort_env** env){
    if(ensure_api()) return WBU_ORT_ERR;
    *env=(wbu_ort_env*)calloc(1,sizeof(wbu_ort_env));
    if(!*env) return WBU_ORT_ERR;
    (*env)->api=g_api;
    OrtStatus* st=g_api->CreateEnv((OrtLoggingLevel)1,"wubuvision",&(*env)->env);
    if(st){ wbu_ort_release_env(*env); *env=NULL; return WBU_ORT_ERR; }
    return WBU_ORT_OK;
}
wbu_ort_status wbu_ort_create_options(wbu_ort_session_options** opts){
    if(ensure_api()) return WBU_ORT_ERR;
    *opts=(wbu_ort_session_options*)calloc(1,sizeof(wbu_ort_session_options));
    if(!*opts) return WBU_ORT_ERR;
    (*opts)->api=g_api;
    OrtStatus* st=g_api->CreateSessionOptions(&(*opts)->opts);
        if(st){ wbu_ort_release_options(*opts); *opts=NULL; return WBU_ORT_ERR; }
        return WBU_ORT_OK;
}
wbu_ort_status wbu_ort_create_session(const wbu_ort_env* env, const wchar_t* model_path, const wbu_ort_session_options* opts, wbu_ort_session** session){
    if(ensure_api()) return WBU_ORT_ERR;
    *session=(wbu_ort_session*)calloc(1,sizeof(wbu_ort_session));
    if(!*session) return WBU_ORT_ERR;
    (*session)->api=g_api;
    OrtStatus* st=g_api->CreateSession(env->env, model_path, opts->opts, &(*session)->session);
    if(st){ wbu_ort_release_session(*session); *session=NULL; return WBU_ORT_ERR; }
    return WBU_ORT_OK;
}
wbu_ort_status wbu_ort_create_memory_info(wbu_ort_memory_info** mi){
    if(ensure_api()) return WBU_ORT_ERR;
    *mi=(wbu_ort_memory_info*)calloc(1,sizeof(wbu_ort_memory_info));
    if(!*mi) return WBU_ORT_ERR;
    (*mi)->api=g_api;
    OrtStatus* st=g_api->CreateMemoryInfo("Cpu",OrtArenaAllocator,0,OrtMemTypeCPU,&(*mi)->mi);
    if(st){ wbu_ort_release_memory_info(*mi); *mi=NULL; return WBU_ORT_ERR; }
    return WBU_ORT_OK;
}
wbu_ort_status wbu_ort_create_tensor(const wbu_ort_memory_info* mi, void* data, size_t nbytes, const int64_t* shape, int ndim, int type, wbu_ort_value** value){
    if(ensure_api()) return WBU_ORT_ERR;
    *value=(wbu_ort_value*)calloc(1,sizeof(wbu_ort_value));
    if(!*value) return WBU_ORT_ERR;
    (*value)->api=g_api;
    OrtStatus* st=g_api->CreateTensorWithDataAsOrtValue(mi->mi, data, nbytes, shape, ndim, (ONNXTensorElementDataType)type, &(*value)->value);
    if(st){ wbu_ort_release_value(*value); *value=NULL; return WBU_ORT_ERR; }
    return WBU_ORT_OK;
}
wbu_ort_status wbu_ort_run(const wbu_ort_session* session, const char* input_name, const wbu_ort_value* input, const char* const* output_names, int n_outputs, wbu_ort_value** outputs){
    if(ensure_api()) return WBU_ORT_ERR;
    if(n_outputs <= 0 || n_outputs > 32) return WBU_ORT_ERR;
    const OrtValue* inarr[1]={ input->value };
    OrtValue* outarr[32];
    for(int i=0;i<n_outputs;i++) outarr[i]=outputs[i]->value;  /* Ort needs the inner OrtValue*, not the wrapper */
    OrtStatus* st=g_api->Run(session->session, NULL, &input_name, inarr, 1, output_names, n_outputs, outarr);
    return st ? WBU_ORT_ERR : WBU_ORT_OK;
}
/* multi-input run */
wbu_ort_status wbu_ort_run_multi(const wbu_ort_session* session, const char* const* input_names, const wbu_ort_value* const* inputs, int n_inputs, const char* const* output_names, int n_outputs, wbu_ort_value** outputs){
    if(ensure_api()) return WBU_ORT_ERR;
    if(n_inputs <= 0 || n_inputs > 16 || n_outputs <= 0 || n_outputs > 32) return WBU_ORT_ERR;
    const OrtValue* inarr[16]; OrtValue* outarr[32];
    for(int i=0;i<n_inputs;i++) inarr[i]=inputs[i]->value;
    for(int i=0;i<n_outputs;i++) outarr[i]=outputs[i]->value;
    OrtStatus* st=g_api->Run(session->session, NULL, input_names, inarr, n_inputs, output_names, n_outputs, outarr);
    return st ? WBU_ORT_ERR : WBU_ORT_OK;
}
const char* wbu_ort_error_string(wbu_ort_status st){ (void)st; return "onnxruntime error"; }
void wbu_ort_release_env(wbu_ort_env* env){ if(env&&env->api&&env->env) env->api->ReleaseEnv(env->env); free(env); }
void wbu_ort_release_options(wbu_ort_session_options* opts){ if(opts&&opts->api&&opts->opts) opts->api->ReleaseSessionOptions(opts->opts); free(opts); }
void wbu_ort_release_session(wbu_ort_session* session){ if(session&&session->api&&session->session) session->api->ReleaseSession(session->session); free(session); }
void wbu_ort_release_memory_info(wbu_ort_memory_info* mi){ if(mi&&mi->api&&mi->mi) mi->api->ReleaseMemoryInfo(mi->mi); free(mi); }
void wbu_ort_release_value(wbu_ort_value* value){ if(value&&value->api&&value->value) value->api->ReleaseValue(value->value); free(value); }
