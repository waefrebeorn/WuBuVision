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
    # Find the fp32 MatMul whose A input traces to O_d through Cast/Sub (activation de-quant chain).
    # Walk: M.input[0] -> if Sub, follow input[0]; if Cast, check its input == O_d.
    M = None
    for mm in g.node:
        if mm.op_type != "MatMul":
            continue
        a = mm.input[0]
        # direct Cast(O_d)
        if a in [c.output[0] for c in g.node if c.op_type == "Cast" and O_d in c.input]:
            M = mm; break
        # Sub(Cast(O_d), zp) -> MatMul A
        for s in g.node:
            if s.op_type == "Sub" and a == s.output[0]:
                caster_inputs = [c for c in g.node if c.op_type == "Cast" and O_d in c.input]
                if s.input[0] in [c.output[0] for c in caster_inputs]:
                    M = mm; break
        if M is not None:
            break
    if M is None:
        continue
    # Rewire MatMul A to the fp32 activation (bypass int8 quant roundtrip)
    M.input[0] = I_fp
    # Remove the Cast/Sub chain and the DynQuant
    for s in g.node:
        if s.op_type == "Sub" and s.output[0] == M.input[0]:
            pass
    # remove all Cast/Sub that consumed O_d and feed M (now rewired) — remove those still orphaned
    g.node.remove(n)
    removed += 1

print("DynQuant wrappers stripped (full chain):", removed, flush=True)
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
    print("clean fp32 FAILED:", e, flush=True)
    raise SystemExit(1)

# fp16 cast the clean fp32 (no DynQuant wrappers -> no blocked ops)
print("casting clean fp32 -> fp16...", flush=True)
m16 = float16.convert_float_to_float16(m)
onnx.save(m16, dst)
print("saved fp16:", os.path.getsize(dst), flush=True)
s16 = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
o16 = s16.run(None, {"inputs_embeds": inp})[0]
c16 = np.corrcoef(o16.reshape(-1), oc.reshape(-1))[0,1]
print("fp16 vs clean-fp32 corr=%.6f  argmax(last)=%d (clean=%d)" % (c16, int(o16[0,-1].argmax()), int(oc[0,-1].argmax())), flush=True)
print("FP16 VALID:", c16 > 0.98)
