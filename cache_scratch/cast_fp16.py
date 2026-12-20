import os, numpy as np, onnx
from onnxconverter_common import float16
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
fp16 = os.path.join(base, "decoder_fp16.onnx")

m = onnx.load(src)
# iterative cast: block ops that cause type mismatches, patch, retry
block = ["DynamicQuantizeLinear"]
saved = False
for attempt in range(12):
    try:
        m16 = float16.convert_float_to_float16(m, op_block_list=list(block))
        onnx.save(m16, fp16)
        print(f"attempt {attempt}: cast OK with block={block}, size={os.path.getsize(fp16)}", flush=True)
        saved = True
        break
    except Exception as e:
        msg = str(e)
        print(f"attempt {attempt} cast fail: {msg[:160]}", flush=True)
        # try to extract an op/type to block
        low = msg.lower()
        if "does not match expected type" in low or "type error" in low or "mismatch" in low:
            # block the op mentioned or a generic int8/cast dequant
            if "DynamicQuantizeLinear" not in block: block.append("DynamicQuantizeLinear")
            if "DequantizeLinear" not in block: block.append("DequantizeLinear")
            if "Cast" not in block: block.append("Cast")
            continue
        break

if not saved:
    print("CAST FAILED after attempts", flush=True)
    raise SystemExit(1)

# verify fp16 vs fp32-dq
import onnxruntime as ort
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
from onnx import shape_inference
def feeds_for(f):
    si = shape_inference.infer_shapes(onnx.load(f))
    feeds = {"inputs_embeds": inp}
    for i in si.graph.input:
        if i.name in feeds: continue
        if i.type.HasField("tensor_type") and i.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            dims = [d.dim_value if d.HasField("dim_value") else 1 for d in i.type.tensor_type.shape.dim]
            feeds[i.name] = np.zeros(dims, dtype=np.float32)
    return feeds
def run(f, feeds):
    s = ort.InferenceSession(f, providers=["CPUExecutionProvider"]); return s.run(None, feeds)[0]
try:
    o16 = run(fp16, feeds_for(fp16)); print("fp16 LOADS OK", flush=True)
    o0 = run(src, feeds_for(src))
    c = np.corrcoef(o16.reshape(-1), o0.reshape(-1))[0,1]
    print("fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d" % (c, int(o16[0,-1].argmax()), int(o0[0,-1].argmax())), flush=True)
    print("FP16 VALID:", c > 0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:200], flush=True)
