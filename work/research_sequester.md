# WuBuVision research sequestration (2026-12-17)

## Modular face detection — FIXED & VERIFIED
Two bugs in wbu/src/yunet/yunet.c (opencv_zoo face_detection_yunet_2023mar):
1. PREPROCESSING: was RGB 0-1 stretched to 640x640. Correct contract (web-confirmed):
   **BGR 0..255, letterbox (aspect-preserving, gray pad 114) to 640x640, NO normalization.**
   ("feeding RGB 0-1 collapses scores"). Now: letterbox BGR 0-255.
2. NMS: old swap-only version didn't dedupe (6 duplicates). Fixed to proper NMS
   (sort by score desc, suppress IoU>thr, reduce count). Now 1 face.
Verified: lena.png -> 1 face (x261 y225 w178 h259); messi.png -> 1 face.
Fast (CPU sub-second). Build: clang64 + native C:/ onnxruntime lib + libz.a, no Vulkan.

## Moon describe — the slow/accurate path (2026-12-17 deep dive)
- cache_scratch/moondream2_llm2.onnx (5.25GB fp32, external .data) + vision.onnx (1.79GB fp32).
  Contract: input_ids [1,T] + vision_embeds [1,729,2048] -> logits [1,T+730,51200]. NO KV cache
  (recompute full sequence each step). test_moon_cli.c: prefix[8]={27,9060,29,198,198,24361,25,220},
  max_new (was 64, now 40), EOS=50256, read last-position logits.
- SPEED/ACCURACY findings:
  * fp32 on 1-CPU sandbox: ~15s/step. Capped-40 run timed out 560s (~step 37, no ANSWER);
    uncapped background OOM'd at step ~63 (exit 127): model 5.25GB + ORT arena ~6.3GB > 8.9GB free
    (system 16.5GB total, 8.9GB free). Not simple RAM OOM — arena growth.
  * int8 DYNAMIC quantize (ORT quantize_dynamic QInt8, local LLM2 -> 1.32GB): FITS memory but
    BROKE accuracy — decode degenerated to next=0 repeated from step 24 (classic LLM dynamic-quant
    collapse). So dynamic int8 is NOT usable for this model.
  * Pre-quantized int8/int4 on HF (Heliosoph decoder_model_merged_int8 1.32GB / q4 824MB;
    onnx-community model_int8 1.42GB / q4 1.24GB) are ACCURATE static-quant BUT have a KV-cache
    HF-decoder contract (input_ids/attention_mask/position_ids/past_key_values -> logits+present),
    NOT the local vision_embeds contract. Using them needs a moondream2 KV-cache decode loop with
    vision injection (embed lookup + past_key_values carry) — the real SPEED path (~2-3x + fits
    memory) but a rewrite of test_moon_cli's decode loop.
  * ORT C api in this build does NOT expose EnableMemoryPattern/SetMemoryPatternOptimization in
    the OrtApi struct (build errors) — could not cap arena via those; would need config entries.
- Modular face detection (separate, FAST + ACCURATE, done): see above.

## Next steps (priority)
1. FIX moon exit 127 / get clean ANSWER (accuracy) — inspect test_moon_cli.c step limit/ANSWER.
2. SPEED: int8/int4 quantization of LLM2 (ORT quantize / W4A32 int4) for CPU decode (~2-3x on AVX2).
3. Modular face detection is the FAST accurate path (done).