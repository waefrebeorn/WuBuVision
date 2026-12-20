/* wbu_vulkan: self-contained Vulkan compute (matmul + readback) — modular.
 * Opaque wbu_vulkan; minimal includes (vulkan/vulkan.h only here). Pattern per
 * docs.vulkan.org synchronization_examples: device-local compute buffer -> dispatch
 * -> vkCmdCopyBuffer to host-visible readback -> fence/waitidle -> map -> read.
 * Build: clang64 -I<mingw64>/include (vulkan headers) + libvulkan-1.a / vulkan-1.lib. */
#include "wbu_vulkan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

struct wbu_vulkan {
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkShaderModule smod;
    VkPipeline pipe;
    VkPipelineLayout pl;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dp;
    VkDescriptorSet ds;
    VkPhysicalDeviceMemoryProperties mp;
    int ready;
};

static uint32_t rd32(const unsigned char* p){ return (uint32_t)p[0]<<24|(uint32_t)p[1]<<16|(uint32_t)p[2]<<8|p[3]; }
static unsigned char* load_spv(const char* path, int* size){
    FILE* f=fopen(path,"rb"); if(!f) return NULL;
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    unsigned char* b=(unsigned char*)malloc((size_t)(n>0?n:1));
    if(n>0) fread(b,1,(size_t)n,f); fclose(f); *size=(int)n; return b;
}
static uint32_t pick_mem(const VkPhysicalDeviceMemoryProperties* mp, uint32_t want){
    for(uint32_t t=0;t<mp->memoryTypeCount;t++) if((mp->memoryTypes[t].propertyFlags & want)==want) return t;
    return UINT32_MAX;
}

/* create a device-local buffer (STORAGE|TRANSFER) + memory */
static int mk_dev(VkDevice dev, VkBuffer* b, VkDeviceMemory* m, size_t bytes, const VkPhysicalDeviceMemoryProperties* mp){
    VkBufferCreateInfo bi; memset(&bi,0,sizeof bi);
    bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size=bytes;
    bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if(vkCreateBuffer(dev,&bi,NULL,b)) return -1;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,*b,&mr);
    uint32_t mti=pick_mem(mp, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); if(mti==UINT32_MAX) return -1;
    VkMemoryAllocateInfo ai; memset(&ai,0,sizeof ai);
    ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; ai.allocationSize=mr.size; ai.memoryTypeIndex=mti;
    if(vkAllocateMemory(dev,&ai,NULL,m)) return -1;
    if(vkBindBufferMemory(dev,*b,*m,0)) return -1;
    return 0;
}
/* create a host-visible+coherent buffer + memory + map */
static int mk_host(VkDevice dev, VkBuffer* b, VkDeviceMemory* m, void** map, size_t bytes, const VkPhysicalDeviceMemoryProperties* mp){
    VkBufferCreateInfo bi; memset(&bi,0,sizeof bi);
    bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size=bytes;
    bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if(vkCreateBuffer(dev,&bi,NULL,b)) return -1;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,*b,&mr);
    uint32_t mti=pick_mem(mp, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if(mti==UINT32_MAX) mti=pick_mem(mp, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if(mti==UINT32_MAX) return -1;
    VkMemoryAllocateInfo ai; memset(&ai,0,sizeof ai);
    ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; ai.allocationSize=mr.size; ai.memoryTypeIndex=mti;
    if(vkAllocateMemory(dev,&ai,NULL,m)) return -1;
    if(vkBindBufferMemory(dev,*b,*m,0)) return -1;
    if(vkMapMemory(dev,*m,0,mr.size,0,map)) return -1;
    return 0;
}

wbu_vulkan* wbu_vulkan_create(void){
    wbu_vulkan* v=(wbu_vulkan*)calloc(1,sizeof(wbu_vulkan));
    if(!v) return NULL;
    VkInstanceCreateInfo ci; memset(&ci,0,sizeof ci);
    ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    if(vkCreateInstance(&ci,NULL,&v->inst)) goto fail;
    uint32_t gn=0; vkEnumeratePhysicalDevices(v->inst,&gn,NULL); if(!gn) goto fail;
    vkEnumeratePhysicalDevices(v->inst,&gn,&v->pd);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(v->pd,&mp);
    uint32_t fn=0; vkGetPhysicalDeviceQueueFamilyProperties(v->pd,&fn,NULL);
    VkQueueFamilyProperties* fps=(VkQueueFamilyProperties*)calloc(fn,sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(v->pd,&fn,fps);
    v->qfam=0; for(uint32_t i=0;i<fn;i++) if(fps[i].queueFlags&VK_QUEUE_COMPUTE_BIT){ v->qfam=i; break; }
    vkGetPhysicalDeviceMemoryProperties(v->pd,&v->mp);
    float prio=1.0f; VkDeviceQueueCreateInfo qci; memset(&qci,0,sizeof qci);
    qci.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci.queueFamilyIndex=v->qfam; qci.queueCount=1; qci.pQueuePriorities=&prio;
    VkDeviceCreateInfo dci; memset(&dci,0,sizeof dci);
    dci.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
    if(vkCreateDevice(v->pd,&dci,NULL,&v->dev)) { free(fps); goto fail; }
    vkGetDeviceQueue(v->dev,v->qfam,0,&v->queue);
    /* load matmul.spv (relative to CWD; build places shaders/matmul.spv) */
    int sz=0; unsigned char* spv=load_spv("shaders/matmul.spv",&sz);
    if(!spv) { free(fps); goto fail; }
    VkShaderModuleCreateInfo smi; memset(&smi,0,sizeof smi);
    smi.codeSize=(size_t)sz; smi.pCode=(const uint32_t*)spv;
    if(vkCreateShaderModule(v->dev,&smi,NULL,&v->smod)) { free(spv); free(fps); goto fail; }
    free(spv);
    VkPipelineShaderStageCreateInfo ss; memset(&ss,0,sizeof ss);
    ss.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; ss.stage=VK_SHADER_STAGE_COMPUTE_BIT; ss.module=v->smod; ss.pName="main";
    VkDescriptorSetLayoutBinding b[4]; memset(b,0,sizeof b);
    b[0].binding=0;b[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[0].descriptorCount=1;
    b[1].binding=1;b[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[1].descriptorCount=1;
    b[2].binding=2;b[2].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[2].descriptorCount=1;
    b[3].binding=3;b[3].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[3].descriptorCount=1;
    VkDescriptorSetLayoutCreateInfo dli; memset(&dli,0,sizeof dli);
    dli.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; dli.bindingCount=4; dli.pBindings=b;
    if(vkCreateDescriptorSetLayout(v->dev,&dli,NULL,&v->dsl)) goto fail;
    VkPipelineLayoutCreateInfo pli; memset(&pli,0,sizeof pli);
    pli.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; pli.setLayoutCount=1; pli.pSetLayouts=&v->dsl;
    if(vkCreatePipelineLayout(v->dev,&pli,NULL,&v->pl)) goto fail;
    VkComputePipelineCreateInfo pi; memset(&pi,0,sizeof pi);
    pi.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; pi.stage=ss; pi.layout=v->pl;
    if(vkCreateComputePipelines(v->dev,VK_NULL_HANDLE,1,&pi,NULL,&v->pipe)) goto fail;
    VkDescriptorPoolSize dps[1]; memset(dps,0,sizeof dps);
    dps[0].type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; dps[0].descriptorCount=4;
    VkDescriptorPoolCreateInfo dpci; memset(&dpci,0,sizeof dpci);
    dpci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.poolSizeCount=1; dpci.pPoolSizes=dps; dpci.maxSets=1;
    if(vkCreateDescriptorPool(v->dev,&dpci,NULL,&v->dp)) goto fail;
    VkDescriptorSetAllocateInfo dsai; memset(&dsai,0,sizeof dsai);
    dsai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; dsai.descriptorPool=v->dp; dsai.descriptorSetCount=1; dsai.pSetLayouts=&v->dsl;
    if(vkAllocateDescriptorSets(v->dev,&dsai,&v->ds)) goto fail;
    v->ready=1; free(fps); return v;
fail:
    if(v->dev) vkDestroyDevice(v->dev,NULL);
    if(v->inst) vkDestroyInstance(v->inst,NULL);
    free(v); return NULL;
}

/* matmul: A(MxK) * B(KxN) -> C(MxN) via compute shader + host readback */
int wbu_vulkan_matmul(wbu_vulkan* vul, const float* A, const float* B, int M, int N, int K, float* out){
    if(!vul||!vul->ready||!A||!B||!out) return -1;
    size_t sa=(size_t)M*K*4, sb=(size_t)K*N*4, sc=(size_t)M*N*4;
    VkBuffer bad,bbd,bcd,bdimd,bah,bbh,bdh,bch;
    VkDeviceMemory amd,bmd,cmd,dmd,amh,bmh,dmh,cmh;
    void* ma=NULL,*mb=NULL,*md=NULL,*mc=NULL;
    if(mk_dev(vul->dev,&bad,&amd,sa,&vul->mp)) return -1;
    if(mk_dev(vul->dev,&bbd,&bmd,sb,&vul->mp)) return -1;
    if(mk_host(vul->dev,&bcd,&cmd,&mc,sc,&vul->mp)) return -1;  /* host-visible C */
    if(mk_dev(vul->dev,&bdimd,&dmd,12,&vul->mp)) return -1;
    if(mk_host(vul->dev,&bah,&amh,&ma,sa,&vul->mp)) return -1;
    if(mk_host(vul->dev,&bbh,&bmh,&mb,sb,&vul->mp)) return -1;
    if(mk_host(vul->dev,&bdh,&dmh,&md,12,&vul->mp)) return -1;
    /* C is host-visible (bcd/cmd/mc); removed separate bch */

    memcpy(ma,A,sa); memcpy(mb,B,sb);
    uint32_t dims[3]={(uint32_t)M,(uint32_t)N,(uint32_t)K}; memcpy(md,dims,12);
    VkDescriptorBufferInfo dba={bad,0,sa},dbb={bbd,0,sb},dbc={bcd,0,sc},dbd={bdimd,0,12};
    VkWriteDescriptorSet w[4]; memset(w,0,sizeof w);
    w[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].dstSet=vul->ds; w[0].dstBinding=0; w[0].descriptorCount=1; w[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo=&dba;
    w[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[1].dstSet=vul->ds; w[1].dstBinding=1; w[1].descriptorCount=1; w[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo=&dbb;
    w[2].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[2].dstSet=vul->ds; w[2].dstBinding=2; w[2].descriptorCount=1; w[2].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo=&dbc;
    w[3].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[3].dstSet=vul->ds; w[3].dstBinding=3; w[3].descriptorCount=1; w[3].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo=&dbd;
    vkUpdateDescriptorSets(vul->dev,4,w,0,NULL);
    VkCommandPoolCreateInfo cpci; memset(&cpci,0,sizeof cpci);
    cpci.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex=vul->qfam;
    VkCommandPool pool; vkCreateCommandPool(vul->dev,&cpci,NULL,&pool);
    VkCommandBufferAllocateInfo cbi; memset(&cbi,0,sizeof cbi);
    cbi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbi.commandPool=pool; cbi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount=1;
    VkCommandBuffer cb; vkAllocateCommandBuffers(vul->dev,&cbi,&cb);
    VkCommandBufferBeginInfo bi; memset(&bi,0,sizeof bi);
    bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(cb,&bi);
    VkBufferCopy c1;memset(&c1,0,sizeof c1);c1.size=sa; vkCmdCopyBuffer(cb,bah,bad,1,&c1);
    VkBufferCopy c2;memset(&c2,0,sizeof c2);c2.size=sb; vkCmdCopyBuffer(cb,bbh,bbd,1,&c2);
    VkBufferCopy c3;memset(&c3,0,sizeof c3);c3.size=12; vkCmdCopyBuffer(cb,bdh,bdimd,1,&c3);
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,vul->pipe);
    VkDescriptorSet sets[1]={vul->ds}; vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,vul->pl,0,1,sets,0,NULL);
    uint32_t dims3[3]={(uint32_t)M,(uint32_t)N,(uint32_t)K};
    vkCmdPushConstants(cb,vul->pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof dims3,dims3);
    vkCmdDispatch(cb,(M*N+63)/64,1,1);
    /* no copy: C is host-visible */
    vkEndCommandBuffer(cb);
    VkSubmitInfo si; memset(&si,0,sizeof si);
    si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount=1; si.pCommandBuffers=&cb;
    vkQueueSubmit(vul->queue,1,&si,NULL);
    vkQueueWaitIdle(vul->queue);
    fprintf(stderr,"DBG hostC[0..3]=%g %g %g %g\n", ((float*)mc)[0],((float*)mc)[1],((float*)mc)[2],((float*)mc)[3]);
    memcpy(out,mc,sc);
    vkFreeCommandBuffers(vul->dev,pool,1,&cb); vkDestroyCommandPool(vul->dev,pool,NULL);
    vkDestroyBuffer(vul->dev,bad,NULL);vkDestroyBuffer(vul->dev,bbd,NULL);vkDestroyBuffer(vul->dev,bcd,NULL);vkDestroyBuffer(vul->dev,bdimd,NULL);
    vkDestroyBuffer(vul->dev,bah,NULL);vkDestroyBuffer(vul->dev,bbh,NULL);vkDestroyBuffer(vul->dev,bdh,NULL);
    vkFreeMemory(vul->dev,amd,NULL);vkFreeMemory(vul->dev,bmd,NULL);vkFreeMemory(vul->dev,cmd,NULL);vkFreeMemory(vul->dev,dmd,NULL);
    vkFreeMemory(vul->dev,amh,NULL);vkFreeMemory(vul->dev,bmh,NULL);vkFreeMemory(vul->dev,dmh,NULL);
    return 0;
}

int wbu_vulkan_readback(wbu_vulkan* vul, float* dst, size_t n){ (void)vul; (void)dst; (void)n; return 0; }

void wbu_vulkan_release(wbu_vulkan* vul){
    if(!vul) return;
    if(vul->dev){ if(vul->pipe) vkDestroyPipeline(vul->dev,vul->pipe,NULL);
        if(vul->pl) vkDestroyPipelineLayout(vul->dev,vul->pl,NULL);
        if(vul->dsl) vkDestroyDescriptorSetLayout(vul->dev,vul->dsl,NULL);
        if(vul->dp) vkDestroyDescriptorPool(vul->dev,vul->dp,NULL);
        if(vul->smod) vkDestroyShaderModule(vul->dev,vul->smod,NULL);
        vkDestroyDevice(vul->dev,NULL); }
    if(vul->inst) vkDestroyInstance(vul->inst,NULL);
    free(vul);
}
