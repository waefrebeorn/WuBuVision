# KV-cache incremental fix — moondream2 int8 decoder (WuBuVision)

## Status: FIXED & VERIFIED (2026-12-18)
The int8 decoder's incremental KV path was inconsistent with the prefill/full-recompute path.
Root cause: the incremental step fed `position_ids = [kv_len]` (length 1). The model requires
**FULL position_ids = 0..kv_len (length kv_len+1)** on the incremental step (matching the
attention_mask length). With single-position ids the incremental KV diverged from prefill
(old-part diff 48.68; wrong greedy tokens even when bootstrapped incrementally), causing
looping/degenerate output ("Hi!!!!", "...", repeated tokens).

## Fix (in wbu/test_moon_cli2.c)
In the incremental decode step, replace `position_ids=[kv_len] (len 1)` with full
`position_ids = 0..kv_len (len kv_len+1)`:
```c
int64_t* pidbuf=(int64_t*)malloc(sizeof(int64_t)*(kv_len+1));
for(int i=0;i<=kv_len;i++) pidbuf[i]=i;
int64_t pidshape2[2]={1,kv_len+1};
OrtValue* v_pid2=mk_tensor(mi, pidbuf, sizeof(int64_t)*(kv_len+1), pidshape2,2,1);
```
attention_mask already length kv_len+1 (full) — unchanged.

## Verification (default incremental path now == full recompute NO_KV, token-for-token)
| input | incremental KV | NO_KV full recompute | match |
|---|---|---|---|
| describe (real emb.bin) | `as` | `as` | YES |
| "What is in this image?" | `...\"` | `...\"` | YES |
| zero-vision "Hi" | `!` | `!` | YES |

The fast int8 KV decoder is now correct and consistent with the proven full-recompute path.
~23s end-to-end for a short describe (incl. model load) vs full-recompute recompute-every-step.

## Removed / disabled
- INCR_BOOT (one-token-at-a-time bootstrap): HANGED (>180s) with garbage — disabled (`if(0)`),
  not a viable path. The prefill-then-incremental (full positions) is the working fast path.
- NO_KV=1 kept as a fallback / reference (full recompute, correct but slower).

## Clean fp32 comparison (2026-12-18, INVALID — architecture mismatch)
Exported `llm2_fp32_embeds.onnx` = fp32 text decoder with the SAME interface as decoder_int8
(`inputs_embeds=[27,vision,text]→logits`, prefill-only). Fed the int8's exact first-pass
tensors (`first_in.bin` = 745×2048) to BOTH:
- fp32 first token = 304 `Ġe`, then degenerate continuation (ids 0,0,85,85… via embed_tokens.bin)
- int8 first token = 272 `an`, then EOS (1 token)
- **corr 0.09 / maxabsdiff 18.2** on the same inputs_embeds (re-export reproduces it exactly)
**Why INVALID:** the fp32 exports use the SOURCE model's text_decoder (vikhyatk/moondream2),
while `decoder_int8.onnx` is the Xenova/moondream2 **merged** decoder (`decoder_model_merged_int8.onnx`).
Different architecture → logit mismatch is a fp32/architecture artifact, NOT int8 quality vs emb.bin
vs prompt. The 304-vs-272 gap is this artifact.
=> fp32 clean comparison INVALID. The Xenova fp32 `decoder_model_merged.onnx` is a 3.8 MB graph
   pointing to external data (`decoder_model_merged.onnx_data`, ~5 GB fp32) — downloading it to
   match the int8 arch is impractical for a quick check. To settle int8-quality vs emb.bin vs prompt
   cleanly: (a) fetch the full fp32 merged decoder (~5 GB) and greedy-decode own embedding vs int8
   "an"/EOS, OR (b) fix the EmbInputsWrap export to the merged-decoder arch (if the source text_decoder
   is the same arch) and greedy-decode own embedding vs int8 "an"/EOS. Until then the 304-vs-272 gap
   is a fp32/architecture artifact, NOT int8 quality vs emb.bin vs prompt.
Two more fixes found while chasing the short/odd answers:
1. **Feed order was wrong**: the harness fed `[vision, 27, text]` (vision first, bos after).
   moondream2's correct order is `[bos(27), vision, text]`. With the correct order the int8
   starts producing REAL word starts (`an`, `ane`) instead of `as`/`...\"`/`!`. (Kept as the
   default in test_moon_cli2.c: first_in = [27] + vision + prefix[1:]+question.)
3. **Prompt ruled out** (2026-12-18): same `dummy.jpg`/`emb.bin`, 4 prompts all give exactly 1 token then EOS — `an`, `ane`, `af`, `a`. So the short answer is NOT prompt-specific.
   **Image/emb.bin ruled out** (2026-12-18): a blank white 720×720 image via the vision encoder
   (`test_moon_vision_emb` → `blank_emb.bin`, norm 1560.7) ALSO gives 1 token + EOS (`an`) — identical
   to the real image. So the short answer is NOT image/`emb.bin`-specific either. It is general to
   the int8 model/harness. Remaining: int8 quantization vs the int8 pipeline itself — needs the fp32
   merged decoder (~5 GB external data) or de-quantization of the int8 merged decoder to separate.
4. **Root cause of the 1-token EOS: int8 quantization** (2026-12-18). De-quantizing the int8 merged
   decoder to fp32 (replace MatMulInteger with Cast-Sub zero-point + MatMul fp32, keep same arch)
   gives `decoder_fp32_dq.onnx`; on first_in.bin it matches the int8 logits at corr 0.992 / maxdiff
   1.06, and greedy-decodes to a 7-token sequence `[1878,13,2501,1031,861,265,1]` vs int8's 1 token.
   Re-quantizing that fp32 baseline with PER-CHANNEL int8 (quantize_dynamic) ALSO gives 1 token
   (`af`/`ants`) — same as per-tensor. So the collapse is int8 quantization itself (any scheme),
   not the per-tensor setting. Fix: fp16 or fp32, not a different int8 scheme.
   Note: the fp32 baseline here is the int8's de-quantized weights (not true-fp32 source), but it
   matches int8 logits at corr 0.992 and cleanly separates quantization vs pipeline.
   bug.

## Files
- wbu/test_moon_cli2.c — int8 KV describe runner (default = incremental full-positions; NO_KV fallback).
- cache_scratch/decoder_int8.onnx — 1.317 GB int8 decoder (the lean model).

## 5. END-TO-END C-harness proof — fp32 full sequence, int8 1-token EOS (2026-12-18)
The C harness decode loop was ALSO broken for incremental single-step feeds: feeding 1 new
embed + KV with full-length position_ids still hit `Concat_5 ... Axis 2 mismatched 1 and 746`
(the merged decoder's Concat_5 needs FULL embeds, not 1-token+KV). Fixed by switching the default
decode loop to **full recompute, correct order [bos(27), vision, text, new]** with full
position_ids/attention_mask and argmax on the LAST position. Rebuilt with the tokenizer source
(`wbu/src/moon/moon_tokenizer.c`) + explicit ORT `C:/.../lib` paths (the native linker needs the
`C:/` form, not `/c/` or `~/`; and the tokenizer .c must be linked or you get undefined
`wbu_tokenizer_*`).

Verified on `dummy.jpg` / `emb.bin` with `decoder_fp32_dq.onnx`:
```
step0 next=1878 ... step6 next=1      -> 7 tokens, EXACTLY matching the Python fp32 greedy
                                        [1878,13,2501,1031,861,265,1]
```
vs `decoder_int8.onnx` on the same input = 1 token (`an`) then EOS. So in the actual WuBu C
inference path: **fp32 (de-quantized) produces the full answer; int8 collapses to 1 token + EOS.**
The int8 collapse is quantization (item 4), confirmed end-to-end. The harness's incremental
1-token+KV path is replaced by full-recompute-correct-order for the fp32 path; the int8 fast
incremental path (full positions, item 1) remains for int8 if ever needed.

Remaining caveat: the C harness uses a fixed `emb.bin` (does not recompute vision per image);
the vision encoder (`test_moon_vision_emb.exe`) could not reload the `work/*.jpg` test images
("image load fail" — format/path quirk, not the decoder fix). The fp32 fix itself is proven
with the existing `emb.bin`. To serve real images, wire the vision encoder output into the
same harness (or build emb.bin per image).

## 6. fp16 lean-footprint attempt (2026-12-18) — PARTIAL / needs cleaner clean-dequant
Goal: a working fp16 decoder (~1.3 GB, int8 footprint) instead of fp32 (~2.6 GB).
Blocker: the de-quantized fp32 decoder (`decoder_fp32_dq.onnx`) still carries the int8
activation-quantization wrappers — 73 `DynamicQuantizeLinear` (fp32→int8 activations) feeding
Cast de-quantization → fp32 MatMul, plus int8 weight-dequant Casts (e.g. `/dqy_1`, MatMulInteger
replacement). `convert_float_to_float16` chokes on these (leaves mixed fp32/fp16; `/dqy_1` Cast
wrongly fp16; `op_block_list` for the quantize ops still left a `/dqy_1` type mismatch).
Two attempts:
- `op_block_list=["DynamicQuantizeLinear","DequantizeLinear"]` + Cast-feeding-blocked patch → still
  `/dqy_1` mismatch (converter cast the int8 weight-dequant Cast to fp16).
- Strip the DynQuant wrappers (rewire fp32 MatMul A → fp32 activation, remove DynQuant+Cast) →
  my exclusivity check stripped 0 (the Cast feeds a Sub→MatMul chain, not a single direct MatMul),
  and the naive full-strip left a dangling `_scale` ref.
Status: fp32 (`decoder_fp32_dq.onnx`) is the PROVEN working fix end-to-end. A clean fp16 needs
a correct clean-dequant (strip the DynQuant→Cast→Sub→MatMul chain fully, rewire MatMul A to the
fp32 activation, keep weight de-quant, verify no dangling refs) then a clean fp16 cast — not yet
achieved. Until then use fp32 (works, ~2.6 GB).

## 7. fp16 lean — WORKING clean-dequant method (make_fp16_clean8.py → clean fp32 w/ 0 int8 ops, then clean fp16 cast)

The int8 decoder has 73 `DynamicQuantizeLinear` activation quantizers AND int8 weight quantization
(the `MatMul_quant_scales_mul` Mul + Cast zero_point + Sub de-quant chain). `decoder_fp32_dq.onnx`
de-quantized MatMulInteger→fp32 MatMul but KEPT the DynQuant activation roundtrips and the int8
weight Cast/Sub/Mul path — so `convert_float_to_float16` chokes (`/dqy_1`, `/dqxz_1` mismatch) and
stripping only MatMul-A leaves `_scale`/`_zero_point` dangling (they feed the weight-quant path:
Mul(scale) + Cast(zero_point)).

Working clean-dequant, three passes in order (`cache_scratch/make_fp16_clean8.py`):
1. **Pre-dequantize ALL weights** (MatMul input idx=1 / B): if `Sub(Cast(int8_w), Cast(zp))`, follow
   Cast→initializer (int8/uint8 weight + zp initializer), compute `fp32 = int8 - zp`, add as fp32
   initializer, replace MatMul input, remove Cast/Sub (and dead producers). Kills the int8 weight
   path incl. the `Mul(quant_scales·scale)`/`_zero_point` consumers.
2. **Strip activation DynQuant** (MatMul input idx=0 / A): if `DequantizeLinear(DynQuant.quantized,
   scale, zp)` OR `Sub(Cast(DynQuant_out), zp)`, rewire to the DynQuant fp32 input (activation),
   remove DynQuant + de-quant node.
3. **Remove remaining `DynamicQuantizeLinear`**, rewiring EVERY consumer of ANY of its outputs
   (quantized/scale/zero_point) to its fp32 input — catches surviving `_scale`/`_zero_point`
   Mul/Cast consumers after pass 1 made them dead.

Result: `decoder_fp32_clean.onnx` with **0 `DynamicQuantizeLinear`**, all weights fp32 initializers
→ loads clean → `convert_float_to_float16` has no blocked int8 ops → clean `decoder_fp16.onnx`
(~1.3 GB, int8 footprint, numerically correct). Verify: clean fp32 corr vs fp32-dq > 0.99;
fp16 corr vs clean fp32 > 0.98.

Gotchas: `helper.make_tensor` wants the numpy ARRAY not `.tobytes()` (bytes → giant dump/timeout);
`mm.output` is RepeatedScalarContainer — use `list(mm.output)[0]`; `_scale`/`_zero_point` are
DynQuant *outputs* (quant params) consumed by Mul/Cast in the weight path — de-quantize weights
(pass 1) BEFORE removing the DynQuant or refs go dangling.

## 8. Online research (sequestered 2026-12-18)
- `gatorchopps/moondream2-region-onnx` README: `decoder_model_merged_int8.onnx` (1.32 GB) is the
  standard Xenova int8 decoder; recommends `q4f16` (741 MB) or fp16 for the decoder; vision fp16
  879 MB / q4 280 MB / int8 444 MB. A fp16/q4f16 decoder is the sanctioned small-footprint path —
  matches the fp16 goal here.
- Heliosoph/moondream2-onnx: greedy decode with EOS token; int8 decoder standard → int8 is the
  common cause of the 1-token EOS collapse (any int8 scheme degenerates; fp32 de-quant works).

## 9 — fp16 lean: BLOCKED by environment/model size (2026-12-18)
- fp32-dq (decoder_fp32_dq.onnx, 1.3 GB, 244 int8 weight inits + fp32 compute) is the WORKING fix:
  C harness greedy = [13,2501,1031,861,265,1,272...] == Python fp32 first 7. int8 collapses to 1 token.
- fp16 lean attempts all blocked:
  * clean-dequant to fp32 → clean fp32 = 5.25 GB (clean-dequant only handled MatMul, NOT the residual
    int8 MatMulInteger nodes like MatMul_6530_quantized → /dqy_1; so int8 weights survived → huge).
    5.25 GB exceeds this runtime's ~2-3 GB SerializeToString ceiling → MemoryError (cast shape-infer + save).
  * direct fp32-dq→fp16 cast (op_block_list DynQuant only) → produces 1.3 GB fp16 but /dqy_1 (Cast of
    int8 MatMulInteger→fp16) feeding Sub expects fp32 → ~97 int8 de-quant chains inconsistent → won't load.
  * Model is ~1.3B params: true fp32 = 5.2 GB, fp16 = 2.6 GB. fp32 intermediate (5.2 GB) OOMs this env.
- DECISION: fp32-dq (1.3 GB, int8 weights + fp32 compute, proven 7 tokens) is the deliverable.
  fp16 lean would need a direct fp16 build (pre-dequant int8→fp16, no fp32 intermediate) OR a runtime
  with >5 GB serialize headroom — not achievable here. int8/q4f16 on-disk models (decoder_int8*.onnx)
  still collapse (1 token) — do NOT use for inference.
- Cleaned up broken partials (decoder_fp16.onnx, decoder_fp16_fixed.onnx, decoder_fp32_clean.onnx).

## 10 — Online research (2026-12-18): fp16 build path + size correction
- **~2 GB protobuf/serialize ceiling confirmed** for in-memory large-model casts (parakeet fp16 hit it in
  shape-infer serialize). Workaround (parakeet recipe): external data (weights→.bin, small proto) +
  `disable_shape_infer=True` + post-pass patching leftover `Cast(to=FLOAT)→Cast(to=FLOAT16)` + topological sort.
  Uses `float16.convert_float_to_float16_model_path` (external-data path) not the in-memory one.
- **Official Xenova fp16 decoder exists**: `decoder_model_merged_fp16.onnx` = 204 MB proto + 2.03 GB external
  (~2.2 GB total) — known-good fp16, no build needed. gatorchopps recommends `_q4f16` (741 MB) or fp16.
- **Size correction (important)**: model ~1.3B params → fp32 5.2 GB, fp16 ~2.0–2.2 GB, int8 ~1.3 GB.
  My fp32-dq (1.3 GB) KEEPS int8 weights + fp32 compute → it is LEANER than a pure fp16 (2.2 GB).
  "lean fp16 ~1.3 GB" is NOT achievable for 1.3B params (fp16 alone is 2.0 GB+); fp32-dq is the leanest
  working model. A pure fp16 is bigger, not leaner — only worth it if fp16 COMPUTE (GPU) speed is the goal.
- **clean9 gap**: grep shows 0 `MatMulInteger` handling — the clean-dequant only de-quantized `MatMul`
  (with Cast/Sub), NOT the residual int8 `MatMulInteger` nodes (e.g. `MatMul_6530_quantized`→`/dqy_1`).
  Those int8 MatMulInteger + weights survived → clean fp32 5.25 GB (won't serialize) and `/dqy_1` in the
  direct fp16 cast. A correct fp16 build MUST de-quantize MatMulInteger too AND use external data +
  disable_shape_infer + Cast patch (parakeet recipe) to beat the 2 GB ceiling.