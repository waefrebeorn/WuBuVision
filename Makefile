# WuBuVision C11 modular build (SLERM ground-up reimplementation)
# The modular engine: wbu/ (opaque structs, minimal includes, C11 only, no god headers).
# OrtRun: pre-allocated output tensors work (NULL-output crashes) — ort 1.32.0 header +
# dlltool-created import lib (scratch/ortofficial/libonnxruntime.dll.a). Vulkan: modular
# wbu/src/vulkan/vulkan_compute.c (matmul via compute shader + host readback; push constants).
GCC ?= clang
CLANG64 := /c/msys64/clang64/bin/clang.exe
MSYS := /c/msys64/usr/bin/bash.exe
SCRATCH := C:/Users/eman5/AppData/Local/hermes/cache/scratch
ORT_HDR := C:/Users/eman5/AppData/Local/hermes/cache/scratch/ortofficial/onnxruntime-win-x64-1.32.0/include
ORT_LIB := C:/Users/eman5/AppData/Local/hermes/cache/scratch/ortofficial/libonnxruntime.dll.a
VKLIB := /c/msys64/mingw64/lib/libvulkan-1.dll.a
VKINC := /c/msys64/mingw64/include
CFLAGS := -O2 -std=c11 -Wall -I wbu/include -I $(ORT_HDR) -I $(VKINC)

OBJS := wbu/src/img/png.c wbu/src/ort/ort_api.c wbu/src/yunet/yunet.c \
        wbu/src/sface/sface.c wbu/src/vulkan/vulkan_compute.c wbu/src/engine/engine.c wbu/main.c

wubuvision_c11_mod.exe: $(OBJS)
	@echo "building modular C11 engine (Ort 1.32.0 + dlltool import lib + Vulkan)..."
	"$(CLANG64)" $(CFLAGS) $(OBJS) "$(ORT_LIB)" "$(SCRATCH)/libz.a" "$(VKLIB)" -o $@
	@echo "done: wubuvision_c11_mod.exe"

clean:
	rm -f wubuvision_c11_mod.exe

# Legacy monolithic sources (superseded by wbu/ modular engine + modular vulkan_compute.c):
#   legacy/wubuvision_c11.c, legacy/vk_compute.c, legacy/tests/test_min*.c
