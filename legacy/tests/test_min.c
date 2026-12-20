
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>
static VkInstance inst; static VkDevice dev; static VkQueue q; static uint32_t qf;
static VkShaderModule sm; static VkPipeline pipe; static VkPipelineLayout pl; static VkDescriptorSetLayout dsl; static VkDescriptorPool dp; static VkDescriptorSet ds;
static VkBuffer bc; static void*mc; static VkDeviceMemory cm;
static unsigned char*load(const char*p,int*s){FILE*f=fopen(p,"rb");if(!f)return 0;fseek(f,0,SEEK_END);long n=ftell(f);fseek(f,0,SEEK_SET);unsigned char*b=malloc(n?n:1);if(n)fread(b,1,n,f);fclose(f);*s=n;return b;}
int main(){
  VkInstanceCreateInfo ci; memset(&ci,0,sizeof ci); ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  if(vkCreateInstance(&ci,0,&inst)){printf("FAIL instance\n");return 1;}
  uint32_t gn=0; vkEnumeratePhysicalDevices(inst,&gn,0); VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst,&gn,&pd);
  uint32_t fn=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&fn,0);
  VkQueueFamilyProperties*fps=calloc(fn,sizeof(VkQueueFamilyProperties)); vkGetPhysicalDeviceQueueFamilyProperties(pd,&fn,fps);
  for(uint32_t i=0;i<fn;i++) if(fps[i].queueFlags&VK_QUEUE_COMPUTE_BIT) qf=i;
  float prio=1; VkDeviceQueueCreateInfo qci; memset(&qci,0,sizeof qci); qci.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci.queueFamilyIndex=qf; qci.queueCount=1; qci.pQueuePriorities=&prio;
  VkDeviceCreateInfo di; memset(&di,0,sizeof di); di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qci;
  if(vkCreateDevice(pd,&di,0,&dev)){printf("FAIL device\n");return 1;}
  vkGetDeviceQueue(dev,qf,0,&q);
  int sz; unsigned char*spv=load("shaders/min.spv",&sz);
  VkShaderModuleCreateInfo smi; memset(&smi,0,sizeof smi); smi.codeSize=sz; smi.pCode=(uint32_t*)spv;
  if(vkCreateShaderModule(dev,&smi,0,&sm)){printf("FAIL shader\n");return 1;}
  VkPipelineShaderStageCreateInfo ss; memset(&ss,0,sizeof ss); ss.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; ss.stage=VK_SHADER_STAGE_COMPUTE_BIT; ss.module=sm; ss.pName="main";
  VkDescriptorSetLayoutBinding b; memset(&b,0,sizeof b); b.binding=0; b.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b.descriptorCount=1;
  VkDescriptorSetLayoutCreateInfo dli; memset(&dli,0,sizeof dli); dli.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; dli.bindingCount=1; dli.pBindings=&b;
  if(vkCreateDescriptorSetLayout(dev,&dli,0,&dsl)){printf("FAIL dsl\n");return 1;}
  VkPipelineLayoutCreateInfo pli; memset(&pli,0,sizeof pli); pli.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; pli.setLayoutCount=1; pli.pSetLayouts=&dsl;
  if(vkCreatePipelineLayout(dev,&pli,0,&pl)){printf("FAIL pl\n");return 1;}
  VkComputePipelineCreateInfo pi; memset(&pi,0,sizeof pi); pi.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; pi.stage=ss; pi.layout=pl;
  if(vkCreateComputePipelines(dev,0,1,&pi,0,&pipe)){printf("FAIL pipe\n");return 1;}
  VkDescriptorPoolSize dps; memset(&dps,0,sizeof dps); dps.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; dps.descriptorCount=1;
  VkDescriptorPoolCreateInfo dpci; memset(&dpci,0,sizeof dpci); dpci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.poolSizeCount=1; dpci.pPoolSizes=&dps; dpci.maxSets=1;
  if(vkCreateDescriptorPool(dev,&dpci,0,&dp)){printf("FAIL dp\n");return 1;}
  VkDescriptorSetAllocateInfo dsai; memset(&dsai,0,sizeof dsai); dsai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; dsai.descriptorPool=dp; dsai.descriptorSetCount=1; dsai.pSetLayouts=&dsl;
  if(vkAllocateDescriptorSets(dev,&dsai,&ds)){printf("FAIL ds\n");return 1;}
  // buffer 1D N=100
  int N=100; size_t bytes=N*4;
  VkBufferCreateInfo bi; memset(&bi,0,sizeof bi); bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size=bytes; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if(vkCreateBuffer(dev,&bi,0,&bc)){printf("FAIL buf\n");return 1;}
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,bc,&mr);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  uint32_t mti=0; for(uint32_t t=0;t<mp.memoryTypeCount;t++){ uint32_t f=mp.memoryTypes[t].propertyFlags; if((f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)&&(f&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)){mti=t;break;} }
  VkMemoryAllocateInfo ai; memset(&ai,0,sizeof ai); ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; ai.allocationSize=mr.size; ai.memoryTypeIndex=mti;
  if(vkAllocateMemory(dev,&ai,0,&cm)){printf("FAIL mem\n");return 1;}
  if(vkBindBufferMemory(dev,bc,cm,0)){printf("FAIL bind\n");return 1;}
  if(vkMapMemory(dev,cm,0,mr.size,0,&mc)){printf("FAIL map\n");return 1;}
  VkDescriptorBufferInfo dbi={bc,0,bytes};
  VkWriteDescriptorSet wd; memset(&wd,0,sizeof wd); wd.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wd.dstSet=ds; wd.dstBinding=0; wd.descriptorCount=1; wd.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wd.pBufferInfo=&dbi;
  vkUpdateDescriptorSets(dev,1,&wd,0,0);
  VkCommandPoolCreateInfo cpci; memset(&cpci,0,sizeof cpci); cpci.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex=qf;
  VkCommandPool pool; vkCreateCommandPool(dev,&cpci,0,&pool);
  VkCommandBufferAllocateInfo cbi; memset(&cbi,0,sizeof cbi); cbi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbi.commandPool=pool; cbi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount=1;
  VkCommandBuffer cb; vkAllocateCommandBuffers(dev,&cbi,&cb);
  VkCommandBufferBeginInfo bi2; memset(&bi2,0,sizeof bi2); bi2.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(cb,&bi2);
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
  VkDescriptorSet sets[1]={ds}; vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,sets,0,0);
  vkCmdDispatch(cb,(N+63)/64,1,1);
  vkEndCommandBuffer(cb);
  VkSubmitInfo si; memset(&si,0,sizeof si); si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount=1; si.pCommandBuffers=&cb;
  vkQueueSubmit(q,1,&si,0);
  vkQueueWaitIdle(q);
  printf("MIN RESULT: C[0]=%f C[99]=%f (expect 1.0 1.0)\n", ((float*)mc)[0], ((float*)mc)[99]);
  return 0;
}
