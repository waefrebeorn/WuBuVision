import os, numpy as np, onnx
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
dst = os.path.join(base, "decoder_fp16.onnx")
BLOCKED = {"DynamicQuantizeLinear", "DequantizeLinear"}
m = onnx.load(src)
print("converting to fp16 (block quantize ops, keep fp32)...", flush=True)
m16 = float16.convert_float_to_float16(m, op_block_list=list(BLOCKED))

# Build consumer map: output name -> list of (node, blocked?)
consumers = {}
for n in m16.graph.node:
    for o in n.output:
        consumers.setdefault(o, []).append(n)
blocked_outputs = set()
for n in m16.graph.node:
    if n.op_type in BLOCKED:
        blocked_outputs.add(n.output[0])

# Patch: any Cast that outputs fp16 but feeds a blocked (fp32) quantize op -> output fp32.
patched = 0
for n in m16.graph.node:
    if n.op_type == "Cast":
        to = None
        for a in n.attribute:
            if a.name == "to": to = a.i
        feeds_blocked = any(c.op_type in BLOCKED for c in consumers.get(n.output[0], []))
        if feeds_blocked and to == onnx.TensorProto.FLOAT16:
            for a in n.attribute:
                if a.name == "to": a.i = onnx.TensorProto.FLOAT
            patched += 1
print("Cast->fp32 (feeding blocked quantize ops) patched:", patched, flush=True)
onnx.save(m16, dst)
print("saved", dst, os.path.getsize(dst), "bytes", flush=True)

import onnxruntime as ort
sess16 = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, 741, 2048)
sess32 = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
out16 = sess16.run(None, {"inputs_embeds": inp})[0]
out32 = sess32.run(None, {"inputs_embeds": inp})[0]
a = out16.reshape(-1); b = out32.reshape(-1)
corr = np.corrcoef(a, b)[0, 1]
print("fp16 vs fp32-dq logits: corr=%.6f maxabsdiff=%.4f" % (corr, np.max(np.abs(a - b))))
print("fp16 last-pos argmax:", int(out16[0, -1].argmax()), " fp32 last-pos argmax:", int(out32[0, -1].argmax()))
print("fp16 VALID (loads + matches fp32):", corr > 0.98)
