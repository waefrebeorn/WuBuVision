#ifndef VK_COMPUTE_H
#define VK_COMPUTE_H
#include <vulkan/vulkan.h>
int vk_init(void);
int vk_matmul(const float*A,const float*B,float*C,int M,int N,int K);
void vk_shutdown(void);
#endif
