
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int main(int argc, char** argv){
    if (argc < 2) { printf("usage: wubuvision <list|council> [image]\n"); return 1; }
    if (!strcmp(argv[1],"list")){
        int rc = system("C:/Users/eman5/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe tools/models_list.py");
        return rc==0?0:1;
    }
    if (!strcmp(argv[1],"council")){
        if (argc < 3) { printf("usage: wubuvision council <image>\n"); return 1; }
        char cmd[2048];
        snprintf(cmd, sizeof cmd, "C:/Users/eman5/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe tools/vision_council.py \"%s\"", argv[2]);
        int rc = system(cmd);
        return rc==0?0:1;
    }
    printf("unknown cmd: %s\n", argv[1]); return 1;
}
