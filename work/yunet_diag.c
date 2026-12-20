#include <stdio.h>
#include <wchar.h>
#include "wbu_yunet.h"
int main(int argc,char**argv){
    const char* p = argc>1?argv[1]:"C:/Users/eman5/wubu/tools/models/yunet.onnx";
    wchar_t wp[512]; MultiByteToWideChar(CP_UTF8,0,p,-1,wp,511); wp[511]=0;
    wbu_yunet* y = wbu_yunet_create(wp);
    printf("yunet_create(%s) = %s\n", p, y?"OK":"NULL");
    if(y) wbu_yunet_release(y);
    return y?0:1;
}
