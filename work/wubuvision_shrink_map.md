# WuBuVision shrink map — via WuBuTiling / wubu-register-stacking / WuBuHIVE
Sequestered 2026-12-17. All three are REAL repos under waefrebeorn (confirmed via GitHub API;
my earlier "not recognizable" call was WRONG — see correction below).

## The three repos (what each shrinks)

### 1. WuBuTiling (wubutiling) — COMPUTE / speed shrink
Quadtree-partitioned GEMM tile grids; traversal order (row-major vs Z-order) swept with tile
shape, measured. Measured on i7-14650HX, pinned to 8 P-cores:
- packed 6×16 + 8 threads, dynamic: **764 GFLOPS (1024³), 802 (2048³)** = 79–86% of MKL
- panel sizing (nt, kt) is the biggest lever (477→708 GFLOPS at 1024³, +48%)
- Z-order/curve: refuted (0.979–1.034 of row-major; cache-oblivious recursion 1.4–1.6× SLOWER)
- dynamic schedule beats static by ~22% at 2048³; 8 threads is the peak (9+ = E-cores)
→ Shrinks the TIME/compute need of wubuvision's GEMM (Zephyr / decoder matmuls): use the
  packed + dynamically-scheduled 8-thread kernel; stop inheriting tile params, re-sweep (nt,kt).

### 2. wubu-register-stacking (wuburesgister) — PRECISION / MEMORY-BUDGET shrink
f16 as a 16-bit cell; bit-exact f16/f32/f64/f128 ladder; register-stacking counts:
int4 8/word, int8 16/128b, f16 32/512b. Measured lane packing (F16C/HFMA2/DP4A/tensor cores).
- 26.07G model sizes: native quant 7.90 GiB (2.60 b/w) < int8 24.3 GiB < f16 48.56 GiB < f32 97.12 GiB
  → f16 is NOT a compression of a 2-bit quant; it simplifies the runtime at a BYTE cost.
- packing cost 1.787 ns/elem scalar, 0.529 eight-wide; all 14 ggml formats, block sizes reconstructed
  from ggml structs (drift breaks the gate).
- two-f16-cell f32 recovery: 8.2e-8 input err, 4.0e-7 GEMM err (K=5376), breaks even vs f32 GEMM
  at f16 ≥ 8.88 TFLOPS.
→ Shrinks the MEMORY/FORMAT need: pick precision by budget (i4/i8 per the stacking counts), prove
  the format with the ladder, and use the packing cost to decide "how many blocks fit."

### 3. WuBuHIVE (wubuhive) — MEMORY SUBSTRATE shrink
Stable-address storage, O(1) erase (linked fixed blocks + skipfield + freelist); plus wb_pack
(f32/f16/i8/i4 per word = the memory budget). C11, no deps, 23620 gate checks.
- hive emit+drop 6.3 ns; iterate 1.81 ns/elem; drop_at 7.1 ns; growing blocks 2.7× faster on erase
- wb_pack budget: 1M elems = 4.0 MB (f32) / 2.0 MB (f16) / 1.0 MB (i8) / 0.5 MB (i4)
  → a 1536 MB budget holds 2/4/8 slots at f16/i8/i4 for the 385M-element slot (735/367.5/183.8 MB)
→ Shrinks the MEMORY/FRAGMENTATION need: hive for stable KV/entity addresses (never move them),
  wb_pack to price the KV cache and weights before allocating (i8/i4 first).

## The concrete memory shrink already built (WuBuVision / moon describe)
- int8 KV-cache HF decoder: `decoder_int8.onnx` = **1.317 GB** vs 5.25 GB fp32 (the 5.25→1.32 GB
  shrink is real and built). KV-cache decode runs (~0.1 s/step). 
- This is the model-memory lever; the three repos above extend it to GEMM speed (Tiling) and
  KV/weight memory budgeting (HIVE wb_pack + register-stacking packing).

## Current status / open items
- int8 KV-cache decoder (1.317 GB) BUILT, FAST, and CORRECT: the incremental KV path needed
  FULL position_ids 0..kv_len (len kv_len+1) on the decode step — with single-position ids it
  diverged from prefill (diff 48.68) and looped. Fixed (work/KV_FIX.md): incremental now matches
  the full recompute (NO_KV) token-for-token on 3 cases (describe / "What is in this image?" /
  zero-vision "Hi"). INCR_BOOT (one-token bootstrap) hung — disabled (`if(0)`). NO_KV kept as
  fallback/reference.
- tokenizer decode crash: FIXED (heap buffer + bounds guard in moon_tokenizer.c).
- Short/odd answers (`as`, `...\"`, `!`) with emb.bin are the int8 model's genuine output and are
  IDENTICAL between the incremental KV and full recompute — i.e. model/image/prompt output, not a
  KV bug. KV decoder correctness is established. A clean fp32-vs-int8 quality check needs a correct
  tokenizer encode (a quick crude-encode fp32 test gave gibberish — test bug).
- **CORRECT ORDER FIX (2026-12-18)**: the harness fed `[vision, 27, text]` (vision first, bos after);
  moondream2's correct order is `[bos(27), vision, text]`. With the correct order the int8 starts
  producing real word starts (`an`, `ane`) instead of `as`/`...\"`/`!`. Still 1 token then EOS for
  all prompts and some still degenerate (`as`/`.`) — but incremental KV == NO_KV (both 1 token then
  EOS), so the KV decoder is correct and the 1-token EOS / remaining degeneracy is model/image/prompt.
  **Prompt ruled out** (2026-12-18): same image/emb.bin, 4 prompts all give exactly 1 token + EOS (`an`/`ane`/`af`/`a`) → NOT prompt-specific.
  **Image/emb.bin ruled out** (2026-12-18): a blank white 720×720 image via the vision encoder (`blank_emb.bin`, norm 1560.7) ALSO gives 1 token + EOS → NOT image/`emb.bin`-specific. General to the int8 model/harness. Remaining: int8 quantization vs the int8 pipeline itself (fp32 merged decoder ~5 GB / de-quantization to separate).
  **ROOT CAUSE = int8 quantization** (2026-12-18): de-quantized the int8 merged decoder to fp32 (`decoder_fp32_dq.onnx`, same arch, corr 0.992/maxdiff 1.06 vs int8 on first_in.bin) → greedy decodes to 7 tokens `[1878,13,2501,1031,861,265,1]` vs int8's 1 token. Re-quantizing that fp32 baseline with PER-CHANNEL int8 ALSO gives 1 token (`af`/`ants`) — so it's int8 quantization itself (any scheme), not per-tensor. Fix = fp16/fp32, not a different int8 scheme. (fp32 baseline is the int8's de-quantized weights, not true-fp32 source, but corr 0.992 cleanly separates quantization vs pipeline.)
  - Next: clean fp32-vs-int8 quality check (correct encode) to know if int8 is degraded or the
    short answers are the image/prompt. **fp32 clean comparison is INVALID** (2026-12-18): the fp32
    exports use the source model's text_decoder while decoder_int8.onnx is the Xenova **merged**
    decoder — corr 0.05–0.09 / maxdiff 18 on the same inputs_embeds, re-export reproduces it. The
    304-vs-272 gap is a fp32/architecture artifact, not signal. To settle int8-quality vs emb.bin vs
    prompt cleanly: use a fp32 matching the int8's EXACT arch (Xenova `decoder_model_merged.onnx`
    fp32 — but it's a 3.8 MB graph + ~5 GB external data, impractical for a quick check; OR fix the
    EmbInputsWrap export to the merged-decoder arch) and greedy-decode own embedding vs int8 "an"/EOS.
- Next: (1) clean fp32-vs-int8 quality check (correct encode) to know if int8 is degraded or the
  short answers are the image/prompt; (2) integrate HIVE wb_pack + register-stacking for KV/weight
  memory budgeting; (3) apply WuBuTiling packed/threaded GEMM for decoder/Zephyr speed.

## Correction recorded
Earlier I told the user wuburesgister/wubuhive were "not recognizable WuBuVision code." That was
wrong — they are real repos (wubu-register-stacking, WuBuHIVE, WuBuTiling). All three shrink real
wubuvision needs (speed, memory/format, memory substrate).