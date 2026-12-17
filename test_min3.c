
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>
static VkInstance inst; static VkDevice dev; static VkQueue q; static uint32_t qfam;
static VkShaderModule sm; static VkPipeline pipe; static VkPipelineLayout pl; static VkDescriptorSetLayout dsl; static VkDescriptorPool dp; static VkDescriptorSet ds;
static unsigned char*load(const char*p,int*s){FILE*f=fopen(p,"rb");if(!f)return 0;fseek(f,0,SEEK_END);long n=ftell(f);fseek(f,0,SEEK_SET);unsigned char*b=malloc(n?n:1);if(n)fread(b,1,n,f);fclose(f);*s=n;return b;}
static uint32_t pick(VkPhysicalDeviceMemoryProperties*mp,uint32_t want){for(uint32_t t=0;t<mp->memoryTypeCount;t++)if((mp->memoryTypes[t].propertyFlags&want)==want)return t;return UINT32_MAX;}
int main(){
  VkInstanceCreateInfo ci; memset(&ci,0,sizeof ci); ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  if(vkCreateInstance(&ci,0,&inst))return 1;
  uint32_t gn=0; vkEnumeratePhysicalDevices(inst,&gn,0); VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst,&gn,&pd);
  uint32_t fn=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&fn,0);
  VkQueueFamilyProperties*fps=calloc(fn,sizeof(VkQueueFamilyProperties)); vkGetPhysicalDeviceQueueFamilyProperties(pd,&fn,fps);
  for(uint32_t i=0;i<fn;i++) if(fps[i].queueFlags&VK_QUEUE_COMPUTE_BIT) qfam=i;
  float prio=1; VkDeviceQueueCreateInfo qci; memset(&qci,0,sizeof qci); qci.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci.queueFamilyIndex=qfam; qci.queueCount=1; qci.pQueuePriorities=&prio;
  VkDeviceCreateInfo di; memset(&di,0,sizeof di); di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qci;
  if(vkCreateDevice(pd,&di,0,&dev))return 1;
  vkGetDeviceQueue(dev,qfam,0,&q);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  int M=3,N=4,K=5; size_t sa=M*K*4,sb=K*N*4,sc=M*N*4;
  // device-local A_d,B_d,C_d ; host staging A_h,B_h,C_h
  VkBuffer bad,bbd,bcd,bah,bbh,bch; VkDeviceMemory amd,bmd,cmd,amh,bmh,cmh; void*ma,*mb,*mc;
  #define MKDEV(b,m,sz){VkBufferCreateInfo bi;memset(&bi,0,sizeof bi);bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;bi.size=sz;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;if(vkCreateBuffer(dev,&bi,0,&b))return 1;VkMemoryRequirements mr;vkGetBufferMemoryRequirements(dev,b,&mr);uint32_t t=pick(&mp,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);VkMemoryAllocateInfo ai;memset(&ai,0,sizeof ai);ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;ai.allocationSize=mr.size;ai.memoryTypeIndex=t;if(vkAllocateMemory(dev,&ai,0,&m))return 1;if(vkBindBufferMemory(dev,b,m,0))return 1;}
  #define MKHOST(b,m,sz,mp_){VkBufferCreateInfo bi;memset(&bi,0,sizeof bi);bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;bi.size=sz;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;if(vkCreateBuffer(dev,&bi,0,&b))return 1;VkMemoryRequirements mr;vkGetBufferMemoryRequirements(dev,b,&mr);uint32_t t=pick(&mp,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);if(t==UINT32_MAX)t=pick(&mp,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);VkMemoryAllocateInfo ai;memset(&ai,0,sizeof ai);ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;ai.allocationSize=mr.size;ai.memoryTypeIndex=t;if(vkAllocateMemory(dev,&ai,0,&m))return 1;if(vkBindBufferMemory(dev,b,m,0))return 1;if(vkMapMemory(dev,m,0,mr.size,0,mp_))return 1;}
  MKDEV(bad,amd,sa) MKDEV(bbd,bmd,sb) MKDEV(bcd,cmd,sc)
  MKHOST(bah,amh,sa,&ma) MKHOST(bbh,bmh,sb,&mb) MKHOST(bch,cmh,sc,&mc)
  float A[15],B[20],C[12]; for(int i=0;i<15;i++)A[i]=(float)(i%3); for(int i=0;i<20;i++)B[i]=(float)(i%4);
  memcpy(ma,A,sa); memcpy(mb,B,sb);
  // shader: matmul.spv (3 storage buffers A,B,C)
  int sz; unsigned char*spv=load("shaders/matmul.spv",&sz);
  VkShaderModuleCreateInfo smi; memset(&smi,0,sizeof smi); smi.codeSize=sz; smi.pCode=(uint32_t*)spv;
  if(vkCreateShaderModule(dev,&smi,0,&sm))return 1;
  VkPipelineShaderStageCreateInfo ss; memset(&ss,0,sizeof ss); ss.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; ss.stage=VK_SHADER_STAGE_COMPUTE_BIT; ss.module=sm; ss.pName="main";
  VkDescriptorSetLayoutBinding b[3]; memset(b,0,sizeof b);
  b[0].binding=0;b[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[0].descriptorCount=1;
  b[1].binding=1;b[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[1].descriptorCount=1;
  b[2].binding=2;b[2].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[2].descriptorCount=1;
  VkDescriptorSetLayoutCreateInfo dli; memset(&dli,0,sizeof dli); dli.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; dli.bindingCount=3; dli.pBindings=b;
  if(vkCreateDescriptorSetLayout(dev,&dli,0,&dsl))return 1;
  VkPushConstantRange pc; memset(&pc,0,sizeof pc); pc.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; pc.offset=0; pc.size=3*sizeof(uint32_t);
  VkPipelineLayoutCreateInfo pli; memset(&pli,0,sizeof pli); pli.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; pli.setLayoutCount=1; pli.pSetLayouts=&dsl; pli.pushConstantRangeCount=1; pli.pPushConstantRanges=&pc;
  if(vkCreatePipelineLayout(dev,&pli,0,&pl))return 1;
  VkComputePipelineCreateInfo pi; memset(&pi,0,sizeof pi); pi.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; pi.stage=ss; pi.layout=pl;
  if(vkCreateComputePipelines(dev,0,1,&pi,0,&pipe))return 1;
  VkDescriptorPoolSize dps[1]; memset(dps,0,sizeof dps); dps[0].type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; dps[0].descriptorCount=3;
  VkDescriptorPoolCreateInfo dpci; memset(&dpci,0,sizeof dpci); dpci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.poolSizeCount=1; dpci.pPoolSizes=dps; dpci.maxSets=1;
  if(vkCreateDescriptorPool(dev,&dpci,0,&dp))return 1;
  VkDescriptorSetAllocateInfo dsai; memset(&dsai,0,sizeof dsai); dsai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; dsai.descriptorPool=dp; dsai.descriptorSetCount=1; dsai.pSetLayouts=&dsl;
  if(vkAllocateDescriptorSets(dev,&dsai,&ds))return 1;
  VkDescriptorBufferInfo dba={bad,0,sa},dbb={bbd,0,sb},dbc={bcd,0,sc};
  VkWriteDescriptorSet w[3]; memset(w,0,sizeof w);
  w[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;w[0].dstSet=ds;w[0].dstBinding=0;w[0].descriptorCount=1;w[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[0].pBufferInfo=&dba;
  w[1].dstSet=ds;w[1].dstBinding=1;w[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[1].pBufferInfo=&dbb;
  w[2].dstSet=ds;w[2].dstBinding=2;w[2].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[2].pBufferInfo=&dbc;
  vkUpdateDescriptorSets(dev,3,w,0,0);
  VkCommandPoolCreateInfo cpci; memset(&cpci,0,sizeof cpci); cpci.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex=qfam;
  VkCommandPool pool; vkCreateCommandPool(dev,&cpci,0,&pool);
  VkCommandBufferAllocateInfo cbi; memset(&cbi,0,sizeof cbi); cbi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbi.commandPool=pool; cbi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount=1;
  VkCommandBuffer cb; vkAllocateCommandBuffers(dev,&cbi,&cb);
  VkCommandBufferBeginInfo bi; memset(&bi,0,sizeof bi); bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(cb,&bi);
  VkBufferCopy c1;memset(&c1,0,sizeof c1);c1.size=sa; vkCmdCopyBuffer(cb,bah,bad,1,&c1);
  VkBufferCopy c2;memset(&c2,0,sizeof c2);c2.size=sb; vkCmdCopyBuffer(cb,bbh,bbd,1,&c2);
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
  VkDescriptorSet sets[1]={ds}; vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,sets,0,0);
  uint32_t pushd[3]={(uint32_t)M,(uint32_t)N,(uint32_t)K};
  vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,3*sizeof(uint32_t),pushd);
  vkCmdDispatch(cb,(M+15)/16,(N+15)/16,1);
  VkBufferCopy c3;memset(&c3,0,sizeof c3);c3.size=sc; vkCmdCopyBuffer(cb,bcd,bch,1,&c3);
  vkEndCommandBuffer(cb);
  VkSubmitInfo si; memset(&si,0,sizeof si); si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount=1; si.pCommandBuffers=&cb;
  vkQueueSubmit(q,1,&si,0);
  vkQueueWaitIdle(q);
  int ok=1; for(int r=0;r<M;r++)for(int c2=0;c2<N;c2++){float acc=0;for(int k=0;k<K;k++)acc+=A[r*K+k]*B[k*N+c2]; if(acc!=C[r*N+c2])ok=0;}
  printf("MIN3 (matmul.spv + proven plumbing): %s (C[0]=%f expect %f)\n", ok?"OK":"WRONG", C[0], A[0]*B[0]);
  return ok?0:2;
}
