// probe_io.cpp — print onnxruntime input/output names + shapes via C++ API (model_data ctor).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "onnxruntime_cxx_api.h"

static std::vector<char> read_file(const char* p){
    FILE* f=fopen(p,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",p); exit(1);} 
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    std::vector<char> b(n); if(fread(b.data(),1,n,f)!=(size_t)n){fprintf(stderr,"read fail\n");exit(1);} fclose(f); return b;
}

int main(int argc,char**argv){
    if(argc<2){ fprintf(stderr,"usage: %s model.onnx\n",argv[0]); return 2; }
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "probe");
    Ort::SessionOptions opts;
    auto model = read_file(argv[1]);
    Ort::Session sess(env, model.data(), model.size(), opts);
    std::vector<std::string> in_names = sess.GetInputNames();
    std::vector<std::string> out_names = sess.GetOutputNames();
    printf("=== INPUTS (%zu) ===\n", in_names.size());
    for(size_t i=0;i<in_names.size();i++){
        auto info = sess.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        printf("in[%zu] %s : nd=%zu dims=[", i, in_names[i].c_str(), shape.size());
        for(auto d : shape) printf("%lld ",(long long)d);
        printf("]\n");
    }
    printf("=== OUTPUTS (%zu) ===\n", out_names.size());
    for(size_t i=0;i<out_names.size();i++){
        auto info = sess.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        printf("out[%zu] %s : nd=%zu dims=[", i, out_names[i].c_str(), shape.size());
        for(auto d : shape) printf("%lld ",(long long)d);
        printf("]\n");
    }
    return 0;
}