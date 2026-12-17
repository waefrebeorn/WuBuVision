
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <windows.h>
#include <vulkan/vulkan.h>
static HMODULE h;
#define LOADB(x) x=(void*)GetProcAddress(h,#x); if(!x){printf("MISSING %s\n",#x);return 1;}
typedef VkResult (WINAPI *PFN_ci)(const VkInstanceCreateInfo*,const VkAllocationCallbacks*,VkInstance*);
typedef VkResult (WINAPI *PFN_ed)(VkInstance,uint32_t*,VkPhysicalDevice*);
typedef VkResult (WINAPI *PFN_qf)(VkPhysicalDevice,uint32_t*,VkQueueFamilyProperties*);
typedef VkResult (WINAPI *PFN_mp)(VkPhysicalDevice,VkPhysicalDeviceMemoryProperties*);
typedef VkResult (WINAPI *PFN_cd)(VkPhysicalDevice,const VkDeviceCreateInfo*,const VkAllocationCallbacks*,VkDevice*);
typedef void (WINAPI *PFN_q)(VkDevice,uint32_t,uint32_t,VkQueue*);
typedef VkResult (WINAPI *PFN_cs)(VkDevice,const VkShaderModuleCreateInfo*,const VkAllocationCallbacks*,VkShaderModule*);
typedef VkResult (WINAPI *PFN_cp)(VkDevice,VkPipelineCache,uint32_t,const VkComputePipelineCreateInfo*,const VkAllocationCallbacks*,VkPipeline*);
typedef VkResult (WINAPI *PFN_cdsl)(VkDevice,const VkDescriptorSetLayoutCreateInfo*,const VkAllocationCallbacks*,VkDescriptorSetLayout*);
typedef VkResult (WINAPI *PFN_cpl)(VkDevice,const VkPipelineLayoutCreateInfo*,const VkAllocationCallbacks*,VkPipelineLayout*);
typedef VkResult (WINAPI *PFN_cdp)(VkDevice,const VkDescriptorPoolCreateInfo*,const VkAllocationCallbacks*,VkDescriptorPool*);
typedef VkResult (WINAPI *PFN_ads)(VkDevice,const VkDescriptorSetAllocateInfo*,VkDescriptorSet*);
typedef void (WINAPI *PFN_uds)(VkDevice,uint32_t,const VkWriteDescriptorSet*,uint32_t,const void*);
typedef VkResult (WINAPI *PFN_ccp)(VkDevice,const VkCommandPoolCreateInfo*,const VkAllocationCallbacks*,VkCommandPool*);
typedef VkResult (WINAPI *PFN_acb)(VkDevice,const VkCommandBufferAllocateInfo*,VkCommandBuffer*);
typedef VkResult (WINAPI *PFN_bc)(VkCommandBuffer,const VkCommandBufferBeginInfo*);
typedef VkResult (WINAPI *PFN_ec)(VkCommandBuffer);
typedef void (WINAPI *PFN_bp)(VkCommandBuffer,VkPipelineBindPoint,VkPipeline);
typedef void (WINAPI *PFN_bds)(VkCommandBuffer,VkPipelineBindPoint,VkPipelineLayout,uint32_t,uint32_t,const VkDescriptorSet*,int32_t,const void*);
typedef void (WINAPI *PFN_dsp)(VkCommandBuffer,uint32_t,uint32_t,uint32_t);
typedef VkResult (WINAPI *PFN_sq)(VkQueue,uint32_t,const VkSubmitInfo*,VkFence);
typedef VkResult (WINAPI *PFN_wi)(VkQueue);
typedef VkResult (WINAPI *PFN_cb)(VkDevice,const VkBufferCreateInfo*,const VkAllocationCallbacks*,VkBuffer*);
typedef void (WINAPI *PFN_br)(VkDevice,VkBuffer,VkMemoryRequirements*);
typedef VkResult (WINAPI *PFN_ma)(VkDevice,const VkMemoryAllocateInfo*,const VkAllocationCallbacks*,VkDeviceMemory*);
typedef VkResult (WINAPI *PFN_bbm)(VkDevice,VkBuffer,VkDeviceMemory,VkDeviceSize);
typedef VkResult (WINAPI *PFN_MapFn)(VkDevice,VkDeviceMemory,VkDeviceSize,VkDeviceSize,VkFlags,void**);
int main(){
  VkDevice dev;
  h=LoadLibraryA("vulkan-1.dll"); if(!h){printf("no vulkan-1.dll\n");return 1;}
  PFN_ci pCreateInstance; LOADB(pCreateInstance)
  PFN_ed pEnumDev; LOADB(pEnumDev)
  PFN_qf pQFProps; LOADB(pQFProps)
  PFN_mp pMemProps; LOADB(pMemProps)
  PFN_cd pCreateDevice; LOADB(pCreateDevice)
  PFN_q pGetQ; LOADB(pGetQ)
  PFN_cs pCreateShader; LOADB(pCreateShader)
  PFN_cp pCreatePipe; LOADB(pCreatePipe)
  PFN_cdsl pCreateDSL; LOADB(pCreateDSL)
  PFN_cpl pCreatePL; LOADB(pCreatePL)
  PFN_cdp pCreateDP; LOADB(pCreateDP)
  PFN_ads pAllocateDS; LOADB(pAllocateDS)
  PFN_uds pUpdateDS; LOADB(pUpdateDS)
  PFN_ccp pCreateCP; LOADB(pCreateCP)
  PFN_acb pAllocateCB; LOADB(pAllocateCB)
  PFN_bc pBeginCB; LOADB(pBeginCB)
  PFN_ec pEndCB; LOADB(pEndCB)
  PFN_bp pBindPipe; LOADB(pBindPipe)
  PFN_bds pBindDS; LOADB(pBindDS)
  PFN_dsp pDispatch; LOADB(pDispatch)
  PFN_sq pSubmit; LOADB(pSubmit)
  PFN_wi pWaitIdle; LOADB(pWaitIdle)
  PFN_cb pCreateBuf; LOADB(pCreateBuf)
  PFN_br pBufReq; LOADB(pBufReq)
  PFN_ma pMemAlloc; LOADB(pMemAlloc)
  PFN_bbm pBindBufMem; LOADB(pBindBufMem)
  PFN_MapFn pMapFn; LOADB(pMapFn)
  VkApplicationInfo ai; memset(&ai,0,sizeof ai); ai.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO; ai.apiVersion=VK_API_VERSION_1_0;
  VkInstanceCreateInfo ci; memset(&ci,0,sizeof ci); ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ci.pApplicationInfo=&ai;
  VkInstance inst; if(pCreateInstance(&ci,0,&inst)){printf("FAIL inst\n");return 1;}
  uint32_t gn=0; pEnumDev(inst,&gn,0); VkPhysicalDevice pd; pEnumDev(inst,&gn,&pd);
  uint32_t fn=0; pQFProps(pd,&fn,0); VkQueueFamilyProperties*fps=calloc(fn,sizeof(VkQueueFamilyProperties)); pQFProps(pd,&fn,fps);
  uint32_t qf=0; for(uint32_t i=0;i<fn;i++) if(fps[i].queueFlags&VK_QUEUE_COMPUTE_BIT) qf=i;
  VkPhysicalDeviceMemoryProperties mp; pMemProps(pd,&mp);
  float prio=1; VkDeviceQueueCreateInfo qci; memset(&qci,0,sizeof qci); qci.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci.queueFamilyIndex=qf; qci.queueCount=1; qci.pQueuePriorities=&prio;
  VkDeviceCreateInfo di; memset(&di,0,sizeof di); di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qci;
  if(pCreateDevice(pd,&di,0,&dev)){printf("FAIL dev\n");return 1;}
  VkQueue q; pGetQ(dev,qf,0,&q);
  int N=100; size_t bytes=N*4;
  VkBufferCreateInfo bi; memset(&bi,0,sizeof bi); bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size=bytes; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  VkBuffer bc; if(pCreateBuf(dev,&bi,0,&bc)){printf("FAIL buf\n");return 1;}
  VkMemoryRequirements mr; pBufReq(dev,bc,&mr);
  uint32_t mti=0; for(uint32_t t=0;t<mp.memoryTypeCount;t++){ uint32_t f=mp.memoryTypes[t].propertyFlags; if((f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)&&(f&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)){mti=t;break;} }
  if(mti==0 && !(mp.memoryTypes[0].propertyFlags&(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))){ printf("no suitable mem type\n"); }
  VkMemoryAllocateInfo ai2; memset(&ai2,0,sizeof ai2); ai2.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; ai2.allocationSize=mr.size; ai2.memoryTypeIndex=mti;
  VkDeviceMemory cm; if(pMemAlloc(dev,&ai2,0,&cm)){printf("FAIL mem\n");return 1;}
  if(pBindBufMem(dev,bc,cm,0)){printf("FAIL bbm\n");return 1;}
  void*mc; if(pMapFn(dev,cm,0,mr.size,0,&mc)){printf("FAIL map\n");return 1;}
  // shader
  FILE*f=fopen("shaders/min.spv","rb"); fseek(f,0,SEEK_END); long sn=ftell(f); fseek(f,0,SEEK_SET); unsigned char*spv=malloc(sn); fread(spv,1,sn,f); fclose(f);
  VkShaderModuleCreateInfo smi; memset(&smi,0,sizeof smi); smi.codeSize=sn; smi.pCode=(uint32_t*)spv;
  VkShaderModule sm; if(pCreateShader(dev,&smi,0,&sm)){printf("FAIL shader\n");return 1;}
  VkPipelineShaderStageCreateInfo ss; memset(&ss,0,sizeof ss); ss.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; ss.stage=VK_SHADER_STAGE_COMPUTE_BIT; ss.module=sm; ss.pName="main";
  VkDescriptorSetLayoutBinding b; memset(&b,0,sizeof b); b.binding=0; b.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b.descriptorCount=1;
  VkDescriptorSetLayoutCreateInfo dli; memset(&dli,0,sizeof dli); dli.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; dli.bindingCount=1; dli.pBindings=&b;
  VkDescriptorSetLayout dsl; if(pCreateDSL(dev,&dli,0,&dsl)){printf("FAIL dsl\n");return 1;}
  VkPipelineLayoutCreateInfo pli; memset(&pli,0,sizeof pli); pli.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; pli.setLayoutCount=1; pli.pSetLayouts=&dsl;
  VkPipelineLayout pl; if(pCreatePL(dev,&pli,0,&pl)){printf("FAIL pl\n");return 1;}
  VkComputePipelineCreateInfo pi; memset(&pi,0,sizeof pi); pi.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; pi.stage=ss; pi.layout=pl;
  VkPipeline pipe; if(pCreatePipe(dev,0,1,&pi,0,&pipe)){printf("FAIL pipe\n");return 1;}
  VkDescriptorPoolSize dps; memset(&dps,0,sizeof dps); dps.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; dps.descriptorCount=1;
  VkDescriptorPoolCreateInfo dpci; memset(&dpci,0,sizeof dpci); dpci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.poolSizeCount=1; dpci.pPoolSizes=&dps; dpci.maxSets=1;
  VkDescriptorPool dp; if(pCreateDP(dev,&dpci,0,&dp)){printf("FAIL dp\n");return 1;}
  VkDescriptorSetAllocateInfo dsai; memset(&dsai,0,sizeof dsai); dsai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; dsai.descriptorPool=dp; dsai.descriptorSetCount=1; dsai.pSetLayouts=&dsl;
  VkDescriptorSet ds; if(pAllocateDS(dev,&dsai,&ds)){printf("FAIL ds\n");return 1;}
  VkDescriptorBufferInfo dbi={bc,0,bytes};
  VkWriteDescriptorSet wd; memset(&wd,0,sizeof wd); wd.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wd.dstSet=ds; wd.dstBinding=0; wd.descriptorCount=1; wd.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wd.pBufferInfo=&dbi;
  pUpdateDS(dev,1,&wd,0,0);
  VkCommandPoolCreateInfo cpci; memset(&cpci,0,sizeof cpci); cpci.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex=qf;
  VkCommandPool pool; if(pCreateCP(dev,&cpci,0,&pool)){printf("FAIL cp\n");return 1;}
  VkCommandBufferAllocateInfo cbi; memset(&cbi,0,sizeof cbi); cbi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbi.commandPool=pool; cbi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount=1;
  VkCommandBuffer cb; if(pAllocateCB(dev,&cbi,&cb)){printf("FAIL cb\n");return 1;}
  VkCommandBufferBeginInfo bi2; memset(&bi2,0,sizeof bi2); bi2.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  if(pBeginCB(cb,&bi2)){printf("FAIL begin\n");return 1;}
  pBindPipe(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
  VkDescriptorSet sets[1]={ds}; pBindDS(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,sets,0,0);
  pDispatch(cb,(N+63)/64,1,1);
  if(pEndCB(cb)){printf("FAIL end\n");return 1;}
  VkSubmitInfo si; memset(&si,0,sizeof si); si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount=1; si.pCommandBuffers=&cb;
  if(pSubmit(q,1,&si,0)){printf("FAIL submit\n");return 1;}
  if(pWaitIdle(q)){printf("FAIL wait\n");return 1;}
  printf("DYNAMIC MIN RESULT: C[0]=%f C[99]=%f (expect 1.0 1.0)\n", ((float*)mc)[0], ((float*)mc)[99]);
  return 0;
}
