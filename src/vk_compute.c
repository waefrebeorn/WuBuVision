
#include "vk_compute.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static VkInstance inst; static VkPhysicalDevice g_pd; static VkDevice dev; static VkQueue queue; static uint32_t qfam;
static VkPhysicalDeviceMemoryProperties g_mp;
static VkShaderModule smod; static VkPipeline pipe; static VkPipelineLayout pl; static VkDescriptorSetLayout dsl; static VkDescriptorPool dp; static VkDescriptorSet ds;
static unsigned char*load_spv(const char*path,int*size){FILE*f=fopen(path,"rb");if(!f)return NULL;fseek(f,0,SEEK_END);long n=ftell(f);fseek(f,0,SEEK_SET);unsigned char*b=malloc((size_t)(n>0?n:1));if(n>0)fread(b,1,(size_t)n,f);fclose(f);*size=n;return b;}
static uint32_t pick_mem(uint32_t want){ for(uint32_t t=0;t<g_mp.memoryTypeCount;t++) if((g_mp.memoryTypes[t].propertyFlags & want)==want) return t; return UINT32_MAX; }
static int mk_dev(VkBuffer*b,VkDeviceMemory*m,size_t bytes){
  VkBufferCreateInfo bi; memset(&bi,0,sizeof bi); bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size=bytes; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if(vkCreateBuffer(dev,&bi,NULL,b)) return -1;
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,*b,&mr);
  uint32_t mti=pick_mem(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); if(mti==UINT32_MAX) return -1;
  VkMemoryAllocateInfo ai; memset(&ai,0,sizeof ai); ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; ai.allocationSize=mr.size; ai.memoryTypeIndex=mti;
  if(vkAllocateMemory(dev,&ai,NULL,m)) return -1;
  if(vkBindBufferMemory(dev,*b,*m,0)) return -1;
  return 0;
}
static int mk_host(VkBuffer*b,VkDeviceMemory*m,void**map,size_t bytes){
  VkBufferCreateInfo bi; memset(&bi,0,sizeof bi); bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size=bytes; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if(vkCreateBuffer(dev,&bi,NULL,b)) return -1;
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,*b,&mr);
  uint32_t mti=pick_mem(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT); if(mti==UINT32_MAX) mti=pick_mem(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT); if(mti==UINT32_MAX) return -1;
  VkMemoryAllocateInfo ai; memset(&ai,0,sizeof ai); ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; ai.allocationSize=mr.size; ai.memoryTypeIndex=mti;
  if(vkAllocateMemory(dev,&ai,NULL,m)) return -1;
  if(vkBindBufferMemory(dev,*b,*m,0)) return -1;
  if(vkMapMemory(dev,*m,0,mr.size,0,map)) return -1;
  return 0;
}
int vk_init(void){
  VkInstanceCreateInfo ci; memset(&ci,0,sizeof ci); ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  if(vkCreateInstance(&ci,NULL,&inst)) return -1;
  uint32_t gn=0; vkEnumeratePhysicalDevices(inst,&gn,NULL); if(!gn) return -1;
  VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst,&gn,&pd); g_pd=pd;
  vkGetPhysicalDeviceMemoryProperties(pd,&g_mp);
  uint32_t fn=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&fn,NULL);
  VkQueueFamilyProperties*fps=calloc(fn,sizeof(VkQueueFamilyProperties)); vkGetPhysicalDeviceQueueFamilyProperties(pd,&fn,fps);
  qfam=0; for(uint32_t i=0;i<fn;i++) if(fps[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qfam=i;break;}
  float prio=1.0f; VkDeviceQueueCreateInfo qci; memset(&qci,0,sizeof qci); qci.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci.queueFamilyIndex=qfam; qci.queueCount=1; qci.pQueuePriorities=&prio;
  VkDeviceCreateInfo dci; memset(&dci,0,sizeof dci); dci.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
  if(vkCreateDevice(pd,&dci,NULL,&dev)) return -1;
  vkGetDeviceQueue(dev,qfam,0,&queue);
  int sz; unsigned char*spv=load_spv("shaders/matmul.spv",&sz); if(!spv) return -1;
  VkShaderModuleCreateInfo smi; memset(&smi,0,sizeof smi); smi.codeSize=sz; smi.pCode=(const uint32_t*)spv;
  if(vkCreateShaderModule(dev,&smi,NULL,&smod)) return -1;
  VkPipelineShaderStageCreateInfo ss; memset(&ss,0,sizeof ss); ss.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; ss.stage=VK_SHADER_STAGE_COMPUTE_BIT; ss.module=smod; ss.pName="main";
  VkDescriptorSetLayoutBinding b[4]; memset(b,0,sizeof b);
  b[0].binding=0;b[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[0].descriptorCount=1;
  b[1].binding=1;b[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[1].descriptorCount=1;
  b[2].binding=2;b[2].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[2].descriptorCount=1;
  b[3].binding=3;b[3].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[3].descriptorCount=1;
  VkDescriptorSetLayoutCreateInfo dli; memset(&dli,0,sizeof dli); dli.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; dli.bindingCount=4; dli.pBindings=b;
  vkCreateDescriptorSetLayout(dev,&dli,NULL,&dsl);
  VkPipelineLayoutCreateInfo pli; memset(&pli,0,sizeof pli); pli.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; pli.setLayoutCount=1; pli.pSetLayouts=&dsl;
  vkCreatePipelineLayout(dev,&pli,NULL,&pl);
  VkComputePipelineCreateInfo pi; memset(&pi,0,sizeof pi); pi.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; pi.stage=ss; pi.layout=pl;
  if(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pi,NULL,&pipe)) return -1;
  VkDescriptorPoolSize dps[1]; memset(dps,0,sizeof dps); dps[0].type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; dps[0].descriptorCount=4;
  VkDescriptorPoolCreateInfo dpci; memset(&dpci,0,sizeof dpci); dpci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.poolSizeCount=1; dpci.pPoolSizes=dps; dpci.maxSets=1;
  vkCreateDescriptorPool(dev,&dpci,NULL,&dp);
  VkDescriptorSetAllocateInfo dsai; memset(&dsai,0,sizeof dsai); dsai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; dsai.descriptorPool=dp; dsai.descriptorSetCount=1; dsai.pSetLayouts=&dsl;
  vkAllocateDescriptorSets(dev,&dsai,&ds);
  free(fps); return 0;
}
int vk_matmul(const float*A,const float*B,float*C,int M,int N,int K){
  size_t sa=(size_t)M*K*4, sb=(size_t)K*N*4, sc=(size_t)M*N*4;
  // device-local compute: A_d,B_d,C_d,Dims_d ; host staging: A_h,B_h,Dims_h (upload), C_h (download)
  VkBuffer bad,bbd,bcd,bdimd,bah,bbh,bdh,bch; VkDeviceMemory amd,bmd,cmd,dmd,amh,bmh,dmh,cmh; void*ma,*mb,*md,*mc;
  if(mk_dev(&bad,&amd,sa)||mk_dev(&bbd,&bmd,sb)||mk_dev(&bcd,&cmd,sc)||mk_dev(&bdimd,&dmd,12)) return -1;
  if(mk_host(&bah,&amh,&ma,sa)||mk_host(&bbh,&bmh,&mb,sb)||mk_host(&bdh,&dmh,&md,12)||mk_host(&bch,&cmh,&mc,sc)) return -1;
  memcpy(ma,A,sa); memcpy(mb,B,sb);
  uint32_t dims[3]={(uint32_t)M,(uint32_t)N,(uint32_t)K}; memcpy(md,dims,12);
  VkDescriptorBufferInfo dba={bad,0,sa},dbb={bbd,0,sb},dbc={bcd,0,sc},dbd={bdimd,0,12};
  VkWriteDescriptorSet w[4]; memset(w,0,sizeof w);
  w[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].dstSet=ds; w[0].dstBinding=0; w[0].descriptorCount=1; w[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo=&dba;
  w[1].dstSet=ds; w[1].dstBinding=1; w[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo=&dbb;
  w[2].dstSet=ds; w[2].dstBinding=2; w[2].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo=&dbc;
  w[3].dstSet=ds; w[3].dstBinding=3; w[3].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo=&dbd;
  vkUpdateDescriptorSets(dev,4,w,0,NULL);
  VkCommandPoolCreateInfo cpci; memset(&cpci,0,sizeof cpci); cpci.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex=qfam;
  VkCommandPool pool; vkCreateCommandPool(dev,&cpci,NULL,&pool);
  VkCommandBufferAllocateInfo cbi; memset(&cbi,0,sizeof cbi); cbi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbi.commandPool=pool; cbi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount=1;
  VkCommandBuffer cb; vkAllocateCommandBuffers(dev,&cbi,&cb);
  VkCommandBufferBeginInfo bi; memset(&bi,0,sizeof bi); bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(cb,&bi);
  VkBufferCopy c1;memset(&c1,0,sizeof c1);c1.size=sa; vkCmdCopyBuffer(cb,bah,bad,1,&c1);
  VkBufferCopy c2;memset(&c2,0,sizeof c2);c2.size=sb; vkCmdCopyBuffer(cb,bbh,bbd,1,&c2);
  VkBufferCopy c3;memset(&c3,0,sizeof c3);c3.size=12; vkCmdCopyBuffer(cb,bdh,bdimd,1,&c3);
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
  VkDescriptorSet sets[1]={ds}; vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,sets,0,NULL);
  vkCmdDispatch(cb,(M*N+63)/64,1,1);
  VkBufferCopy c4;memset(&c4,0,sizeof c4);c4.size=sc; vkCmdCopyBuffer(cb,bcd,bch,1,&c4);
  vkEndCommandBuffer(cb);
  VkSubmitInfo si; memset(&si,0,sizeof si); si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount=1; si.pCommandBuffers=&cb;
  vkQueueSubmit(queue,1,&si,NULL);
  vkQueueWaitIdle(queue);
  memcpy(C,mc,sc);
  vkFreeCommandBuffers(dev,pool,1,&cb); vkDestroyCommandPool(dev,pool,NULL);
  vkDestroyBuffer(dev,bad,NULL);vkDestroyBuffer(dev,bbd,NULL);vkDestroyBuffer(dev,bcd,NULL);vkDestroyBuffer(dev,bdimd,NULL);
  vkDestroyBuffer(dev,bah,NULL);vkDestroyBuffer(dev,bbh,NULL);vkDestroyBuffer(dev,bdh,NULL);vkDestroyBuffer(dev,bch,NULL);
  vkFreeMemory(dev,amd,NULL);vkFreeMemory(dev,bmd,NULL);vkFreeMemory(dev,cmd,NULL);vkFreeMemory(dev,dmd,NULL);
  vkFreeMemory(dev,amh,NULL);vkFreeMemory(dev,bmh,NULL);vkFreeMemory(dev,dmh,NULL);vkFreeMemory(dev,cmh,NULL);
  return 0;
}
void vk_shutdown(void){ if(dev){vkDestroyDevice(dev,NULL);dev=NULL;} if(inst){vkDestroyInstance(inst,NULL);inst=NULL;} }
