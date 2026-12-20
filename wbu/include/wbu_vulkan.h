#ifndef WBU_VULKAN_H
#define WBU_VULKAN_H
#include <stddef.h>
typedef struct wbu_vulkan wbu_vulkan;
wbu_vulkan* wbu_vulkan_create(void);
int wbu_vulkan_matmul(wbu_vulkan* vul, const float* a, const float* b, int m, int k, int n, float* out);
int wbu_vulkan_readback(wbu_vulkan* vul, float* dst, size_t n);
void wbu_vulkan_release(wbu_vulkan* vul);
#endif
