#include <stdio.h>
#include <wchar.h>
#include <windows.h>
#include "onnxruntime_c_api.h"
int main(int argc,char**argv){
    const char* p = argc>1?argv[1]:"C:/Users/eman5/wubu/tools/models/yunet.onnx";
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env=NULL; OrtStatus* st = api->CreateEnv((OrtLoggingLevel)3,"diag",&env);
    if(st){ printf("env fail\n"); return 1; }
    OrtSessionOptions* opts=NULL; api->CreateSessionOptions(&opts);
    api->SetIntraOpNumThreads(opts, 4);
    wchar_t wp[512]; MultiByteToWideChar(CP_UTF8,0,p,-1,wp,511); wp[511]=0;
    OrtSession* sess=NULL;
    st = api->CreateSession(env, wp, opts, &sess);
    if(st){ printf("CREATE FAILED (see ORT log above)\n"); return 1; }
    printf("YUNET SESSION OK\n");
    api->ReleaseSession(sess); api->ReleaseSessionOptions(opts); api->ReleaseEnv(env);
    return 0;
}
