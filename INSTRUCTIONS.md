# WuBuVision — handoff instructions (CPU shard)

Repo: waefrebeorn/WuBuVision, branch main. This file + work/*.md are the state of play.

## Where the project stands
- Engine: `wbu/` C11 ONNX/Vulkan vision engine (ort/yunet/sface/moon tokenizer+vision/vulkan compute), CLI tests `wbu/test_moon_*.c`, `wbu/main.c`. Root `wubuvision.c` is the Vulkan path (`src/`, `shaders/`); `legacy/tests/` holds the moved root tests.
- Moon vision work: int8 KV-cache decoder `decoder_int8.onnx` = 1.317 GB built/fast/correct; incremental KV needs FULL position_ids 0..kv_len on the decode step (fix in `work/KV_FIX.md`); INCR_BOOT one-token bootstrap hung → disabled (`if(0)`); NO_KV kept as fallback/reference.
- Prompt order fixed: `[bos(27), vision, text]` (was `[vision, 27, text]`).
- Tokenizer decode crash fixed (heap buffer + bounds guard in `wbu/src/moon/moon_tokenizer.c`).

## Open items (in priority order)
1. **fp32-vs-int8 quality check, settled cleanly** — `work/wubuvision_shrink_map.md` lines 63-74: int8 quantization itself is the root cause of 1-token-EOS answers (per-channel re-quant of the fp32 baseline ALSO gives 1 token). Fix = fp16/fp32, not another int8 scheme. A clean check needs a fp32 matching the int8's EXACT arch (Xenova merged decoder fp32, or fix the EmbInputsWrap export to the merged-decoder arch) then greedy-decode own embedding vs int8 `an`/EOS.
2. **fp16 decoder build — saved but unverified** — `cache_scratch/decoder_fp16.onnx` (+ `.data`, local only, NOT pushed) saved 2026-12-19 03:46; ORT load verification failed on a Concat type error. Scripts: `cache_scratch/cast_fp16.py`, `clean_fp16_v2.py`, `clean_fp16_from_modelpath.py`, `fix_fp16_dtype.py`, `make_fp16*.py`, `patch_fp16.py`. Next: capture the ORT load error, fix the cast, verify load, then run the quality check from item 1 on fp16.
3. **Integrate HIVE wb_pack + register-stacking** for KV/weight memory budgeting (`work/wubuvision_shrink_map.md` §2-3: wb_pack prices f32/f16/i8/i4 per word; hive for stable-address storage).
4. **Apply WuBuTiling packed/dynamic 8-thread GEMM** for decoder/Zephyr matmul speed; re-sweep (nt,kt) panel sizing instead of inherited tile params (`work/wubuvision_shrink_map.md` §1).
5. int8 KV decoder correctness is established (incremental KV == full recompute token-for-token on 3 cases; blank-image and prompt ruled out). Do not re-debug KV; the remaining degeneracy is quantization (item 1/2).

## CPU / Vulkan note
No GPU and no Vulkan hardware on the shard: Vulkan must come up on CPU (lavapipe/llvmpipe software rasterizer) or the `src/`+`shaders/` path stays untested there. The ONNX path (`wbu/ort`) does not need Vulkan at all — run moon vision CLI tests through it first.

## Not pushed (local only, multi-GB)
`cache_scratch/decoder_*.onnx(.data)`, `embed_tokens.bin`, `emb.bin`, `first_in.bin` copies are NOT in the repo. Re-export or transfer them separately before running decoder tests; the small graphs + scripts ARE pushed under `cache_scratch/`.
