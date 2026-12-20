import os, numpy as np, onnx
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
clean = os.path.join(base, "decoder_fp32_clean.onnx")
fp16 = os.path.join(base, "decoder_fp16.onnx")

m = onnx.load(src); g = m.graph
def op(o): return [n for n in g.node if n.op_type == o]
def find_producer(name):
    for n in g.node:
        if name in n.output: return n
    return None

# --- strip activation int8 roundtrip: MatMul A = Sub(Cast(DynQuant_out), zp) -> fp32 activation ---
# For each MatMul, look at A; if A = Sub(Cast(DynQuant_out), zp), rewire A to the fp32 activation (DynQuant input).
stripped = 0
for mm in list(op("MatMul")):
    a = mm.input[0]
    sub = find_producer(a)
    if sub is None or sub.op_type != "Sub": continue
    caster = find_producer(sub.input[0])
    if caster is None or caster.op_type != "Cast": continue
    dq = find_producer(caster.input[0])
    if dq is None or dq.op_type != "DynamicQuantizeLinear": continue
    # rewire MatMul A -> fp32 activation (the DynQuant input)
    mm.input[0] = dq.input[0]
    g.node.remove(dq); g.node.remove(caster); g.node.remove(sub)
    stripped += 1

print("stripped activation DynQuant roundtrips:", stripped, flush=True)
print("remaining DynamicQuantizeLinear:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)
onnx.save(m, clean)
print("clean fp32 saved:", os.path.getsize(clean), flush=True)

import onnxruntime as ort
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
# feed KV dummies (fp32-dq requires them); shapes from graph
def kv_shapes():
    sh = {}
    for i in g.input:
        if "past_key_values" in i.name:
            # infer shape from the model's shape inference if available; use large
            pass
    return sh
# Try running clean fp32; if KV shapes unknown, use shape inference via onnx
try:
    from onnx import shape_inference
    si = shape_inference.infer_shapes(onnx.load(clean))
    feeds = {"inputs_embeds": inp}
    for i in si.graph.input:
        if i.name in feeds: continue
        if i.type.HasField("tensor_type") and i.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            dims = [d.dim_value if d.HasField("dim_value") else 1 for d in i.type.tensor_type.shape.dim]
            feeds[i.name] = np.zeros(dims, dtype=np.float32)
    def run(f, feeds):
        s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
        return s.run(None, feeds)[0]
    oc = run(clean, feeds); print("clean fp32 LOADS OK", flush=True)
    o0 = run(src, feeds)
    print("clean vs fp32-dq corr=%.6f" % np.corrcoef(o0.reshape(-1), oc.reshape(-1))[0,1], flush=True)
    # fp16 clean cast
    print("casting clean fp32 -> fp16...", flush=True)
    m16 = float16.convert_float_to_float16(onnx.load(clean))
    onnx.save(m16, fp16)
    print("fp16 saved:", os.path.getsize(fp16), flush=True)
    o16 = run(fp16, feeds)
    c = np.corrcoef(o16.reshape(-1), oc.reshape(-1))[0,1]
    print("fp16 vs clean-fp32 corr=%.6f argmax(last)=%d clean=%d" % (c, int(o16[0,-1].argmax()), int(oc[0,-1].argmax())), flush=True)
    print("FP16 VALID:", c > 0.98)
except Exception as e:
    print("FAILED:", type(e).__name__, e, flush=True)
