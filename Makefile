GCC ?= gcc
VKINC ?= ../WuBuZephyr/suite_tmp/work/vkspike
LIBV ?= ../WuBuZephyr/suite_tmp/work/vkfft2/libvulkan-1.a
GLSLANG ?= ../WuBuZephyr/suite_tmp/work/vkspike/glslangValidator.exe
CFLAGS = -O2 -std=c11 -Iinclude -Isrc -I$(VKINC)

all: wubuvision

shaders/matmul.spv: shaders/matmul.comp
	$(GLSLANG) -V -o shaders/matmul.spv shaders/matmul.comp

wubuvision: src/wubuvision.c src/registry.c src/minijson.c src/vk_compute.c shaders/matmul.spv
	$(GCC) $(CFLAGS) src/wubuvision.c src/registry.c src/minijson.c src/vk_compute.c $(LIBV) -o $@

clean:
	rm -f wubuvision shaders/matmul.spv
