#ifndef MINIJSON_H
#define MINIJSON_H
#include <stddef.h>
typedef struct JVal JVal;
struct JVal { int type; // 0 obj 1 arr 2 str 3 num 4 bool 5 null
  union { struct { char **keys; struct JVal **vals; int n, cap; } o;
          struct { struct JVal **items; int n, cap; } a;
          char *s; double num; int b; } u; };
JVal json_parse(const char *text);
void json_free(JVal *v);
JVal json_get(JVal o, const char *key);
JVal json_arr_get(JVal a, int i);
int json_len(JVal a);
char *json_str(JVal o, const char *key);
double json_num(JVal o, const char *key);
int json_bool(JVal o, const char *key);
#endif
