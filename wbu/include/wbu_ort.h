#ifndef WBU_ORT_H
#define WBU_ORT_H
#include <stddef.h>
#include <stdint.h>
/* Opaque ONNX Runtime C API wrappers. The heavy onnxruntime_c_api.h is
 * confined to src/ort/ort_api.c — not visible to any caller. */
typedef struct wbu_ort_env wbu_ort_env;
typedef struct wbu_ort_session_options wbu_ort_session_options;
typedef struct wbu_ort_session wbu_ort_session;
typedef struct wbu_ort_memory_info wbu_ort_memory_info;
typedef struct wbu_ort_value wbu_ort_value;
typedef enum { WBU_ORT_OK = 0, WBU_ORT_ERR = 1 } wbu_ort_status;
wbu_ort_status wbu_ort_create_env(wbu_ort_env** env);
wbu_ort_status wbu_ort_create_options(wbu_ort_session_options** opts);
wbu_ort_status wbu_ort_create_session(const wbu_ort_env* env, const wchar_t* model_path, const wbu_ort_session_options* opts, wbu_ort_session** session);
wbu_ort_status wbu_ort_create_memory_info(wbu_ort_memory_info** mi);
wbu_ort_status wbu_ort_create_tensor(const wbu_ort_memory_info* mi, void* data, size_t nbytes, const int64_t* shape, int ndim, int type, wbu_ort_value** value);
wbu_ort_status wbu_ort_run(const wbu_ort_session* session, const char* input_name, const wbu_ort_value* input, const char* const* output_names, int n_outputs, wbu_ort_value** outputs);
wbu_ort_status wbu_ort_run_multi(const wbu_ort_session* session, const char* const* input_names, const wbu_ort_value* const* inputs, int n_inputs, const char* const* output_names, int n_outputs, wbu_ort_value** outputs);
const char* wbu_ort_error_string(wbu_ort_status st);
void wbu_ort_release_env(wbu_ort_env* env);
void wbu_ort_release_options(wbu_ort_session_options* opts);
void wbu_ort_release_session(wbu_ort_session* session);
void wbu_ort_release_memory_info(wbu_ort_memory_info* mi);
void wbu_ort_release_value(wbu_ort_value* value);
#endif
