import os, numpy as np, onnx
from onnx import helper, TensorProto
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
clean = os.path.join(base, "decoder_fp32_clean.onnx")
fp16 = os.path.join(base, "decoder_fp16.onnx")

m = onnx.load(src); g = m.graph

# --- precomputed indexes for O(1) lookups ---
node_by_out = {}          # output tensor name -> node
init_by_name = {}         # initializer name -> TensorProto
for n in g.node:
    for o in n.output: node_by_out[o] = n
for i in g.initializer: init_by_name[i.name] = i
graph_inputs = {i.name for i in g.input}
graph_outputs = {o.name for o in g.output}

def prod(name): return node_by_out.get(name)
def init_of(name): return init_by_name.get(name)
def follow_cast(name):
    n = node_by_out.get(name)
    if n is not None and n.op_type=="Cast" and len(n.input)>=1: return n.input[0]
    return name
def add_fp32_init(fp, tag):
    arr = np.ascontiguousarray(np.asarray(fp, dtype=np.float32))
    nm = "__fp32_%s" % tag
    t = helper.make_tensor(nm, TensorProto.FLOAT, list(arr.shape), arr)
    t.raw_data = arr.tobytes()   # ensure data present (make_tensor+dims left it empty on this build)
    g.initializer.append(t); init_by_name[nm] = t
    return nm
def remove_node(n):
    g.node.remove(n)
    for o in list(n.output): node_by_out.pop(o, None)

def pre_dequant_weight(mm, idx):
    a = mm.input[idx]; sub = prod(a)
    if sub is None or sub.op_type!="Sub": return False
    c0 = prod(sub.input[0])
    if c0 is None or c0.op_type!="Cast": return False
    w_name = follow_cast(sub.input[0]); z_name = follow_cast(sub.input[1])
    w_init = init_of(w_name); z_init = init_of(z_name)
    if w_init is None or z_init is None: return False
    if w_init.data_type not in (TensorProto.INT8, TensorProto.UINT8): return False
    dt = np.int8 if w_init.data_type==TensorProto.INT8 else np.uint8
    wa = np.frombuffer(w_init.raw_data, dtype=dt).astype(np.float32).reshape(list(w_init.dims))
    if z_init.data_type == TensorProto.FLOAT:
        z = np.frombuffer(z_init.raw_data, dtype=np.float32)
    else:
        z = np.float32(z_init.int32_data[0] if z_init.int32_data else 0)
    fp = wa - z
    mm.input[idx] = add_fp32_init(fp, "w%d"%abs(hash(list(mm.output)[0]+str(idx))%10**9))
    remove_node(sub)
    if c0 is not None: remove_node(c0)
    zc = prod(sub.input[1])
    if zc is not None and zc.op_type=="Cast": remove_node(zc)
    return True
def strip_act(mm, idx):
    a = mm.input[idx]; dq = prod(a)
    if dq is not None and dq.op_type=="DequantizeLinear":
        src = dq.input[0]
        D = node_by_out.get(src)
        if D is not None and D.op_type=="DynamicQuantizeLinear":
            mm.input[idx]=D.input[0]; remove_node(dq); remove_node(D); return True
        return False
    sub = prod(a)
    if sub is None or sub.op_type!="Sub": return False
    caster = prod(sub.input[0])
    if caster is None or caster.op_type!="Cast": return False
    dq = prod(caster.input[0])
    if dq is not None and dq.op_type=="DynamicQuantizeLinear":
        mm.input[idx]=dq.input[0]; remove_node(dq); remove_node(caster); remove_node(sub); return True
    return False

for mm in [n for n in g.node if n.op_type=="MatMul"]:
    if len(mm.input)>=2: pre_dequant_weight(mm,1)
for mm in [n for n in g.node if n.op_type=="MatMul"]:
    if len(mm.input)>=1: strip_act(mm,0)
# remove remaining DynQuant, rewire ALL consumers (build reverse map once)
consumers = {}
for n in g.node:
    for inn in n.input: consumers.setdefault(inn, []).append(n)
changed=True; guard=0
while changed and guard<300:
    guard+=1; changed=False
    for D in [n for n in g.node if n.op_type=="DynamicQuantizeLinear"]:
        for o in list(D.output):
            for c in list(consumers.get(o, [])):
                for i,inn in enumerate(c.input):
                    if inn==o: c.input[i]=D.input[0]
        remove_node(D); changed=True; break

# dedupe init names
seen=set()
for i in g.initializer:
    if i.name in seen: i.name = i.name+"_d%d"%len(seen)
    seen.add(i.name)
print("remaining DynQuant:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)

# reachability prune from outputs: remove dead nodes + their initializers (int8 weights) -> minimal fp32 graph
producer2 = {}
for n in g.node:
    for o in n.output: producer2[o] = n
needed_node_ids = set()
queue = [o.name for o in g.output]
seen2 = set()
while queue:
    t = queue.pop()
    if t in seen2: continue
    seen2.add(t)
    n = producer2.get(t)
    if n is not None and id(n) not in needed_node_ids:
        needed_node_ids.add(id(n))
        for inp in n.input:
            if inp not in seen2:
                queue.append(inp)
node_by_id = {id(n): n for n in g.node}
pruned_nodes = 0
for n in list(g.node):
    if id(n) not in needed_node_ids:
        g.node.remove(n); pruned_nodes += 1
# needed initializers: inputs of needed nodes, or graph inputs/outputs
needed_init_names = set()
for nid in needed_node_ids:
    n = node_by_id[nid]
    for inp in n.input:
        if inp in init_by_name: needed_init_names.add(inp)
graph_in_names = {i.name for i in g.input}
graph_out_names = {o.name for o in g.output}
pruned = 0
for i in list(g.initializer):
    if i.name not in needed_init_names and i.name not in graph_in_names and i.name not in graph_out_names:
        g.initializer.remove(i); pruned += 1
print("pruned (nodes+inits):", pruned_nodes, "nodes,", pruned, "initializers", flush=True)
# also drop ANY int8/uint8 initializers (all weights pre-dequantized to fp32 by clean-dequant)
removed_int8 = 0
for i in list(g.initializer):
    if i.data_type in (TensorProto.INT8, TensorProto.UINT8):
        g.initializer.remove(i); removed_int8 += 1
print("removed int8/uint8 initializers:", removed_int8, flush=True)

# diagnostic: size of cleaned model + can it serialize?
tot_bytes = sum(len(i.raw_data) for i in g.initializer)
print("cleaned model: inits", len(g.initializer), "weight bytes", tot_bytes, flush=True)
try:
    _s = m.SerializeToString(); print("clean fp32 serialize OK len", len(_s), flush=True); del _s
except MemoryError:
    print("clean fp32 serialize MEMORY ERROR (likely ~2GB limit or malformed tensor)", flush=True)

# cast cleaned model to fp16 IN MEMORY (no int8 ops remain -> clean cast), save fp16, verify vs fp32-dq
from onnxconverter_common import float16
print("casting cleaned fp32 -> fp16 in memory...", flush=True)
m16 = float16.convert_float_to_float16(m)
onnx.save(m16, fp16)
print("fp16 saved:", os.path.getsize(fp16), flush=True)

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
    feeds = feeds_for(fp16)
    o16 = run(fp16, feeds); print("fp16 LOADS OK", flush=True)
    o0 = run(src, feeds_for(src))
    c = np.corrcoef(o16.reshape(-1), o0.reshape(-1))[0,1]
    print("fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d" % (c, int(o16[0,-1].argmax()), int(o0[0,-1].argmax())), flush=True)
    print("FP16 VALID:", c > 0.98, flush=True)
except Exception as e:
    print("FAILED:", type(e).__name__, str(e)[:200], flush=True)
