#ifndef REGISTRY_H
#define REGISTRY_H
typedef struct { char *name, *type, *weights, *index, *status; } Model;
int registry_load(const char *path, Model **out, int *count);
void registry_free(Model *m, int count);
#endif
