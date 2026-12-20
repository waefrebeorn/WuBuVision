import os, numpy as np, onnx
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
clean_fp32 = os.path.join(base, "decoder_fp32_clean.onnx")
dst = os.path.join(base, "decoder_fp16.onnx")

m = onnx.load(src)
g = m.graph
removed = 0
for n in list(g.node):
    if n.op_type != "DynamicQuantizeLinear":
        continue
    O_d = n.output[0]; I_fp = n.input[0]
    # find de-quantization Cast taking O_d
    caster = None
    for c in g.node:
        if c.op_type == "Cast" and O_d in c.input:
            caster = c; break
    if caster is None:
        continue
    # is the Cast EXCLUSIVE to one MatMul A? count consumers of caster output
    caster_consumers = [mm for mm in g.node if caster.output[0] in mm.input]
    matmuls = [mm for mm in caster_consumers if mm.op_type == "MatMul"]
    if len(matmuls) != 1:
        continue  # shared Cast -> leave wrapper (safe)
    M = matmuls[0]
    # rewire MatMul A to fp32 activation; remove caster and DynQuant
    M.input[0] = I_fp
    g.node.remove(caster)
    g.node.remove(n)
    removed += 1

print("DynQuant wrappers stripped (exclusive):", removed, flush=True)
onnx.save(m, clean_fp32)
print("saved clean fp32:", os.path.getsize(clean_fp32), flush=True)

import onnxruntime as ort
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
try:
    sc = ort.InferenceSession(clean_fp32, providers=["CPUExecutionProvider"])
    oc = sc.run(None, {"inputs_embeds": inp})[0]
    s0 = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    o0 = s0.run(None, {"inputs_embeds": inp})[0]
    print("clean fp32 LOADS. vs fp32-dq corr=%.6f" % np.corrcoef(o0.reshape(-1), oc.reshape(-1))[0,1], flush=True)
except Exception as e:
    print("clean fp32 FAILED to load:", e, flush=True)
    raise SystemExit(1)

# fp16 cast the clean fp32 (no quantize wrappers -> no blocking)
print("casting clean fp32 -> fp16...", flush=True)
m16 = float16.convert_float_to_float16(m)
onnx.save(m16, dst)
print("saved fp16:", os.path.getsize(dst), flush=True)
s16 = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
o16 = s16.run(None, {"inputs_embeds": inp})[0]
c16 = np.corrcoef(o16.reshape(-1), oc.reshape(-1))[0,1]
print("fp16 vs clean-fp32 corr=%.6f  argmax(last)=%d (clean=%d)" % (c16, int(o16[0,-1].argmax()), int(oc[0,-1].argmax())), flush=True)
print("FP16 VALID:", c16 > 0.98)
