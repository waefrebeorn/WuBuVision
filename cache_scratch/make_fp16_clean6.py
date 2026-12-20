import os, numpy as np, onnx
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
clean = os.path.join(base, "decoder_fp32_clean.onnx")
fp16 = os.path.join(base, "decoder_fp16.onnx")

m = onnx.load(clean); g = m.graph
SCALE = "/transformer/h.0/ln/Add_1_output_0_scale"

# who references _scale in clean?
ref_nodes = [n for n in g.node if SCALE in n.input]
print("clean nodes referencing _scale:", len(ref_nodes))
# is _scale an initializer in clean?
inits = {i.name for i in g.initializer}
print("_scale in clean initializers:", SCALE in inits)

# where does _scale come from in fp32-dq?
m0 = onnx.load(src); g0 = m0.graph
prod0 = None
for n in g0.node:
    if SCALE in n.output: prod0 = n; break
in0 = {i.name for i in g0.initializer}
print("fp32-dq _scale producer node:", prod0.op_type if prod0 else None, "| is initializer:", SCALE in in0)

if prod0 is not None and SCALE not in inits:
    # copy the producer node (and its input initializers) into clean
    clean_inits = {i.name for i in g.initializer}
    def add_node(n):
        # copy node, and ensure its input initializers exist
        g.node.append(n)
    # copy producer subtree (producer may itself depend on initializers or prior nodes)
    # simplest: copy producer node; if its inputs are initializers, add those too
    def ensure_init(name):
        if name in clean_inits or name in [i.name for i in g.input] or name in g.output:
            return
        # find initializer in fp32-dq
        for i in g0.initializer:
            if i.name == name:
                g.initializer.append(i); clean_inits.add(name); return
    # copy producer and any nodes upstream that aren't initializers
    def copy_subtree(name, seen=None):
        if seen is None: seen=set()
        if name in seen: return
        seen.add(name)
        n = prod0 if name==SCALE else find_prod_in(g0, name)
        if n is None: return
        for inp in n.input: ensure_init(inp); copy_subtree(inp, seen)
        g.node.append(n)
    def find_prod_in(g, name):
        for n in g.node:
            if name in n.output: return n
        return None
    copy_subtree(SCALE)
    print("re-added _scale producer subtree; clean nodes now:", len(g.node))

onnx.save(m, clean)
print("clean fp32 re-saved:", os.path.getsize(clean), flush=True)

import onnxruntime as ort
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
from onnx import shape_inference
si = shape_inference.infer_shapes(onnx.load(clean))
feeds = {"inputs_embeds": inp}
for i in si.graph.input:
    if i.name in feeds: continue
    if i.type.HasField("tensor_type") and i.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
        dims = [d.dim_value if d.HasField("dim_value") else 1 for d in i.type.tensor_type.shape.dim]
        feeds[i.name] = np.zeros(dims, dtype=np.float32)
def run(f, feeds):
    s = ort.InferenceSession(f, providers=["CPUExecutionProvider"]); return s.run(None, feeds)[0]
try:
    oc = run(clean, feeds); print("clean fp32 LOADS OK", flush=True)
    o0 = run(src, feeds)
    print("clean vs fp32-dq corr=%.6f" % np.corrcoef(o0.reshape(-1), oc.reshape(-1))[0,1], flush=True)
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
