# WuBuVision

C11 + Vulkan vision engine. Loads multiple vision models and runs them
together for **multi-opinion scoring** (2nd/3rd/4th opinion) so a frame or
take gets several fast independent reads instead of one.

## Build (Windows / MinGW-w64 C11)
    build.bat            # compiles shaders (glslangValidator) + engine (gcc)
Requires: MinGW-w64 gcc 16, Vulkan headers (vkspike), glslangValidator.

## Run
    wubuvision list                 # show registry + which models have weights
    wubuvision describe <image>     # one model read
    wubuvision ensemble <image>     # all models -> combined opinion/scores

## Models (see models/registry.json)
- moondream3   : SigLIP-style ViT encoder (weights: moondream3_vision_weights.bin + index). Runtime needs the dumped .bin (see tools/DUMP_WEIGHTS.md) and a JSON parser.
- sface / yunet: face detection/likeness (ONNX).
- add any model to the registry for a second/third/fourth opinion.

## Vulkan
All heavy matmuls run on Vulkan compute (shaders/matmul.comp -> matmul.spv).
