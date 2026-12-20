import os, numpy as np, onnx
from onnx import helper, TensorProto
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
fp16 = os.path.join(base, "decoder_fp16.onnx")
fixed = os.path.join(base, "decoder_fp16_fixed.onnx")
src = os.path.join(base, "decoder_fp32_dq.onnx")

m = onnx.load(fp16)  # onnx.load ignores type check
g = m.graph
inits = {i.name: i for i in g.initializer}
producers = {}
for n in g.node:
    for o in n.output: producers[o] = n
consumers = {}
for n in g.node:
    for inn in n.input: consumers.setdefault(inn, []).append(n)

def is_fp16_tensor(name):
    if name in inits:
        return inits[name].data_type == TensorProto.FLOAT16
    n = producers.get(name)
    return n is not None and _node_out_f16(n, name)

def _node_out_f16(n, out):
    # crude: if node is Cast with to=fp16, or inputs fp16 and not a fp32-ops
    for a in n.attribute:
        if a.name == "to" and a.i == TensorProto.FLOAT16: return True
    return None

def add_cast(inp, outp, to):
    n = helper.make_node("Cast", [inp], [outp], to=to)
    g.node.append(n); return outp

# find /dqy_1 producer and its consumer(s)
assert "/dqy_1" in producers, "/dqy_1 not found"
n1 = producers["/dqy_1"]
print("dqy_1 producer op:", n1.op_type, "inputs:", list(n1.input), flush=True)
# consumers expecting fp32
cs = consumers.get("/dqy_1", [])
print("dqy_1 consumers:", [(c.op_type, list(c.input)) for c in cs], flush=True)
# pick the first consumer that is a MatMul (the fp32-expecting one)
target = None
for c in cs:
    if c.op_type == "MatMul":
        target = c; break
if target is None:
    target = cs[0]
print("target consumer:", target.op_type, "inputs:", list(target.input), flush=True)

# Build coherent fp32 island around target:
# 1) cast /dqy_1 fp16->fp32
c1_out = "/dqy_1_f32"
add_cast("/dqy_1", c1_out, TensorProto.FLOAT)
# 2) for each of target's inputs that is fp16 (and not /dqy_1), cast fp16->fp32
new_inputs = []
for i, inp in enumerate(target.input):
    if inp == "/dqy_1":
        new_inputs.append(c1_out); continue
    # determine dtype: if initializer fp16 or producer fp16 -> cast to fp32
    dt = None
    if inp in inits: dt = inits[inp].data_type
    else:
        p = producers.get(inp)
        if p is not None:
            for a in p.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT16: dt = TensorProto.FLOAT16
    if dt == TensorProto.FLOAT16:
        co = f"{inp}_f32"
        add_cast(inp, co, TensorProto.FLOAT)
        new_inputs.append(co)
    else:
        new_inputs.append(inp)
# 3) replace target inputs
del target.input[:]
target.input.extend(new_inputs)
# 4) cast target output fp32->fp16 for downstream (target now fp32 MatMul)
t_out = target.output[0]
cast_out = f"{t_out}_f32out"
add_cast(t_out, cast_out, TensorProto.FLOAT16)
# redirect downstream consumers of t_out to cast_out
for c in consumers.get(t_out, []):
    for k, inn in enumerate(c.input):
        if inn == t_out: c.input[k] = cast_out
# if t_out is a graph output, replace
for o in g.output:
    if o.name == t_out: o.name = cast_out

onnx.save(m, fixed)
print("saved fixed fp16:", os.path.getsize(fixed), flush=True)

# verify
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
    o16 = run(fixed, feeds_for(fixed)); print("FIXED fp16 LOADS OK", flush=True)
    o0 = run(src, feeds_for(src))
    c = np.corrcoef(o16.reshape(-1), o0.reshape(-1))[0,1]
    print("fixed fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d" % (c, int(o16[0,-1].argmax()), int(o0[0,-1].argmax())), flush=True)
    print("FP16 FIXED VALID:", c > 0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:200], flush=True)
