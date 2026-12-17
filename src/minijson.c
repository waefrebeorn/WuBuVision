
#include "minijson.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdio.h>
static const char *P;
static void ws(void){ while(*P&&isspace((unsigned char)*P))P++; }
static char* ps(void){ ws(); if(*P!='"'){P++;return NULL;} P++; size_t cap=64,n=0; char*s=malloc(cap);
  while(*P&&*P!='"'){ if(*P=='\\'){P++;char c=*P++;switch(c){case'n':c='\n';break;case't':c='\t';break;case'r':c='\r';break;case '"':c='"';break;case '\\':c='\\';break;} if(n+1>=cap){cap*=2;s=realloc(s,cap);} s[n++]=c; }
  else { if(n+1>=cap){cap*=2;s=realloc(s,cap);} s[n++]=*P++; } }
  if(*P=='"')P++; s[n]=0; return s;
}
static JVal pv(void){
  ws(); JVal v; memset(&v,0,sizeof v);
  if(*P=='{'){ P++; v.type=0; v.u.o.n=v.u.o.cap=0; v.u.o.keys=NULL; v.u.o.vals=NULL;
    ws(); if(*P=='}'){P++;return v;}
    while(1){ ws(); char*k=ps(); ws(); if(*P==':')P++; JVal val=pv();
      if(v.u.o.n>=v.u.o.cap){v.u.o.cap=v.u.o.cap?v.u.o.cap*2:8; v.u.o.keys=realloc(v.u.o.keys,v.u.o.cap*sizeof(char*)); v.u.o.vals=realloc(v.u.o.vals,v.u.o.cap*sizeof(JVal*));}
      v.u.o.keys[v.u.o.n]=k; JVal*cp=malloc(sizeof(JVal)); *cp=val; v.u.o.vals[v.u.o.n]=cp; v.u.o.n++;
      ws(); if(*P==','){P++;continue;} if(*P=='}'){P++;break;} P++; }
  } else if(*P=='['){ P++; v.type=1; v.u.a.n=v.u.a.cap=0; v.u.a.items=NULL;
    ws(); if(*P==']'){P++;return v;}
    while(1){ JVal val=pv();
      if(v.u.a.n>=v.u.a.cap){v.u.a.cap=v.u.a.cap?v.u.a.cap*2:8; v.u.a.items=realloc(v.u.a.items,v.u.a.cap*sizeof(JVal*));}
      JVal*cp=malloc(sizeof(JVal)); *cp=val; v.u.a.items[v.u.a.n++]=cp;
      ws(); if(*P==','){P++;continue;} if(*P==']'){P++;break;} P++; }
  } else if(*P=='"'){ v.type=2; v.u.s=ps(); }
  else if(!strncmp(P,"true",4)){v.type=4;v.u.b=1;P+=4;}
  else if(!strncmp(P,"false",5)){v.type=4;v.u.b=0;P+=5;}
  else if(!strncmp(P,"null",4)){v.type=5;P+=4;}
  else { v.type=3; v.u.num=strtod(P,(char**)&P); }
  return v;
}
JVal json_parse(const char*t){ P=t; return pv(); }
void json_free(JVal*v){ if(!v)return; if(v->type==2)free(v->u.s); else if(v->type==0||v->type==1){ struct JVal** items = v->type==0?v->u.o.vals:v->u.a.items; int n = v->type==0?v->u.o.n:v->u.a.n; for(int i=0;i<n;i++) json_free(items[i]); free(items);} }
JVal json_get(JVal o,const char*k){ if(o.type!=0) return (JVal){0}; for(int i=0;i<o.u.o.n;i++) if(o.u.o.keys[i]&&!strcmp(o.u.o.keys[i],k)) return *o.u.o.vals[i]; return (JVal){0}; }
JVal json_arr_get(JVal a,int i){ if(a.type!=1||i<0||i>=a.u.a.n) return (JVal){0}; return *a.u.a.items[i]; }
int json_len(JVal a){ return a.type==1?a.u.a.n:0; }
char* json_str(JVal o,const char*k){ JVal c=json_get(o,k); return c.type==2?c.u.s:NULL; }
double json_num(JVal o,const char*k){ JVal c=json_get(o,k); return c.type==3?c.u.num:0; }
int json_bool(JVal o,const char*k){ JVal c=json_get(o,k); return c.type==4?c.u.b:0; }
