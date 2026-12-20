/* test/test_simple_matmul.c: modular test case (was monolithic test_min3.c).
 * Splits the monolith: shared harness (test_harness.h) + this modular case. */
#include "test_harness.h"
#include <stdio.h>

int main(void){
    setvbuf(stdout,NULL,_IONBF,0);
    test_session ts;
    if(!test_session_open(&ts, L"C:/Users/eman5/AppData/Local/hermes/cache/scratch/simple.onnx")){
        printf("SESSION_OPEN_FAILED\n"); return 1;
    }
    printf("SESSION_OPEN_OK\n");
    float in[4]={1,2,3,4};
    float out[4];
    int64_t ishape[2]={1,4}, oshape[2]={1,4};
    const char* inames[1]={"X"}; const char* onames[1]={"Y"};
    int ok = test_run_prealloc(&ts, "X", in, sizeof(in), ishape, 2, out, sizeof(out), oshape, 2, onames, 1);
    printf("RUN_%s out[0]=%g out[15]=%g\n", ok?"OK":"FAIL", out[0], out[15]);
    test_session_close(&ts);
    return ok?0:2;
}
