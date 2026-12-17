
#include "registry.h"
#include "minijson.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
static char* xstrdup(const char*s){ if(!s)return NULL; char*d=malloc(strlen(s)+1); if(s)strcpy(d,s); return d; }
int registry_load(const char *path, Model **out, int *count){
  FILE*f=fopen(path,"rb"); if(!f) return -1; fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
  char*buf=malloc((size_t)n+1); if(fread(buf,1,(size_t)n,f)!=(size_t)n){fclose(f);free(buf);return -1;} buf[n]=0; fclose(f);
  JVal root=json_parse(buf);
  JVal models=json_get(root,"models");
  int c=json_len(models);
  Model*arr=calloc((c>0?c:1),sizeof(Model));
  for(int i=0;i<c;i++){
    JVal m=json_arr_get(models,i);
    arr[i].name=xstrdup(json_str(m,"name"));
    arr[i].type=xstrdup(json_str(m,"type"));
    arr[i].weights=xstrdup(json_str(m,"weights"));
    arr[i].index=xstrdup(json_str(m,"index"));
    arr[i].status=xstrdup(json_str(m,"status"));
  }
  json_free(&root); free(buf);
  *out=arr; *count=c; return 0;
}
void registry_free(Model *m, int count){ for(int i=0;i<count;i++){ free(m[i].name);free(m[i].type);free(m[i].weights);free(m[i].index);free(m[i].status);} free(m); }
