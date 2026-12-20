import os, numpy as np, onnx
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")       # proven working fp32
clean = os.path.join(base, "decoder_fp32_clean.onnx")  # strip DynQuant wrappers
fp16 = os.path.join(base, "decoder_fp16.onnx")         # lean fp16
int8 = os.path.join(base, "decoder_int8.onnx")

# --- step 1: strip DynamicQuantizeLinear wrappers from fp32-dq (rewire MatMul A to fp32 activation) ---
g = onnx.load(src).graph
def nodes_op(op): return [n for n in g.node if n.op_type == op]
def produced():
    s=set()
    for n in g.node: s.update(n.output)
    for i in g.initializer: s.add(i.name)
    for i in g.input: s.add(i.name)
    return s

def find_matmul_using(od):
    """Find fp32 MatMul whose A input is Cast(od) or Sub(Cast(od), zp)."""
    casters = {c.output[0]: c for c in nodes_op("Cast") if od in c.input}
    subs = {s.output[0]: s for s in nodes_op("Sub")}
    for mm in nodes_op("MatMul"):
        a = mm.input[0]
        if a in casters:
            # Cast(od) is activation de-quant for a MatMulInteger -> rewire to fp32 activation
            # check the Cast's input[0] (the fp32 activation) is a graph input not produced by DynQuant output
            return mm, casters[a]
    return None, None

stripped = 0
for D in list(nodes_op("DynamicQuantizeLinear")):
    od = D.output[0]
    mm, caster = find_matmul_using(od)
    if mm is None:
        continue
    # rewire MatMul A -> the fp32 activation (Cast.input[0], or Sub.input[0] if Sub(Cast,zp))
    a_in = caster.input[0]
    # if MatMul A was Sub(Cast(od),zp), follow to Cast then to fp32 activation
    if a_in == od:
        a_in = caster.input[0]
    mm.input[0] = a_in
    # remove the DynQuant and the Cast/Sub chain feeding this MatMul A
    g.node.remove(D)
    # remove Cast that produced od (if its only consumer was D/this path)
    for c in list(nodes_op("Cast")):
        if od in c.input and c.output[0] in [x for n in g.node for x in n.input]:
            pass  # keep Cast if still consumed
    stripped += 1

# --- step 2: remove any node with a dangling input (not produced/initialized/input) ---
changed = True
while changed:
    changed = False
    prod = produced()
    keep = []
    for n in list(g.node):
        if any((i not in prod and i not in [o for o in g.output]) for i in n.input):
            g.node.remove(n); changed = True; break
        keep.append(n)
print("stripped DynQuant:", stripped, flush=True)

onnx.save(onnx.load(src) if False else onnx.ModelProto(), clean) if False else None
# re-load graph object and save
m = onnx.load(src)
m.graph = g
onnx.save(m, clean)
print("clean fp32 saved:", os.path.getsize(clean), flush=True)

import onnxruntime as ort
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
def run(f):
    s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
    return s.run(None, {"inputs_embeds": inp})[0]
try:
    oc = run(clean)
    print("clean fp32 LOADS OK", flush=True)
except Exception as e:
    print("clean fp32 FAILED:", e, flush=True)
    raise SystemExit(1)
o0 = run(src)
print("clean vs fp32-dq corr=%.6f" % np.corrcoef(o0.reshape(-1), oc.reshape(-1))[0,1], flush=True)

# --- step 3: clean fp16 cast (no DynQuant wrappers -> no blocked ops) ---
print("casting clean fp32 -> fp16...", flush=True)
m16 = float16.convert_float_to_float16(onnx.load(clean))
onnx.save(m16, fp16)
print("fp16 saved:", os.path.getsize(fp16), flush=True)
o16 = run(fp16)
print("fp16 vs clean-fp32 corr=%.6f argmax(last)=%d clean=%d" % (
    np.corrcoef(o16.reshape(-1), oc.reshape(-1))[0,1],
    int(o16[0,-1].argmax()), int(oc[0,-1].argmax())), flush=True)
print("FP16 VALID:", np.corrcoef(o16.reshape(-1), oc.reshape(-1))[0,1] > 0.98)
