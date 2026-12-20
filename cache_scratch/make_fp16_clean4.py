import os, numpy as np, onnx
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
clean = os.path.join(base, "decoder_fp32_clean.onnx")
fp16 = os.path.join(base, "decoder_fp16.onnx")

m = onnx.load(src)
g = m.graph

def op(op): return [n for n in g.node if n.op_type == op]
def byout(op, outname):
    for n in g.node:
        if n.op_type == op and outname in n.output:
            return n
    return None
def produced():
    s = set()
    for n in g.node: s.update(n.output)
    for i in g.initializer: s.add(i.name)
    for i in g.input: s.add(i.name)
    return s

# --- strip DynamicQuantizeLinear wrappers: MatMul A = Sub(Cast(DynQuant_out), zp) -> fp32 activation ---
stripped = 0
for D in list(op("DynamicQuantizeLinear")):
    od = D.output[0]
    # find MatMul whose input[0] is Sub(Cast(od), zp)
    sub = None
    for s in op("Sub"):
        if s.output[0] in [mm.input[0] for mm in op("MatMul")] and od in s.input[0]:
            sub = s; break
    if sub is None:
        continue
    # the Cast between DynQuant output and Sub
    caster = None
    for c in op("Cast"):
        if od in c.input and c.output[0] == sub.input[0]:
            caster = c; break
    if caster is None:
        continue
    # rewire MatMul A -> fp32 activation (Cast.input[0])
    for mm in op("MatMul"):
        if mm.input[0] == sub.output[0]:
            mm.input[0] = caster.input[0]
            break
    # remove DynQuant, Cast, Sub
    g.node.remove(D)
    g.node.remove(caster)
    g.node.remove(sub)
    stripped += 1

# --- remove any node with a dangling input (not produced/initialized/output) ---
changed = True
while changed:
    changed = False
    prod = produced()
    for n in list(g.node):
        if any((i not in prod and i not in g.output) for i in n.input):
            g.node.remove(n); changed = True; break

print("stripped DynQuant wrappers:", stripped, flush=True)
onnx.save(m, clean)
print("clean fp32 saved:", os.path.getsize(clean), flush=True)

import onnxruntime as ort
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
def run(f):
    s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
    return s.run(None, {"inputs_embeds": inp})[0]
try:
    oc = run(clean); print("clean fp32 LOADS OK", flush=True)
except Exception as e:
    print("clean fp32 FAILED:", e, flush=True); raise SystemExit(1)
o0 = run(src)
print("clean vs fp32-dq corr=%.6f" % np.corrcoef(o0.reshape(-1), oc.reshape(-1))[0,1], flush=True)

# --- clean fp16 cast (no DynQuant wrappers) ---
print("casting clean fp32 -> fp16...", flush=True)
m16 = float16.convert_float_to_float16(onnx.load(clean))
onnx.save(m16, fp16)
print("fp16 saved:", os.path.getsize(fp16), flush=True)
o16 = run(fp16)
c = np.corrcoef(o16.reshape(-1), oc.reshape(-1))[0,1]
print("fp16 vs clean-fp32 corr=%.6f argmax(last)=%d clean=%d" % (c, int(o16[0,-1].argmax()), int(oc[0,-1].argmax())), flush=True)
print("FP16 VALID:", c > 0.98)
