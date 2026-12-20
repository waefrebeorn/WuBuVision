import os, numpy as np, onnx, gc
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
fp16 = os.path.join(base, "decoder_fp16.onnx")   # model_path output: fp16 compute + fp16 w + 73 DynQuant

m = onnx.load(fp16)
g = m.graph
node_by_out={}; init_by_name={}
for n in g.node:
    for o in n.output: node_by_out[o]=n
for i in g.initializer: init_by_name[i.name]=i
def prod(n): return node_by_out.get(n)

# For each MatMul (fp16) whose input chain contains DynamicQuantizeLinear:
#   follow input[0]/[1] back through Cast(fp32->fp16)/Cast(int8->fp32)/Sub/DequantizeLinear
#   to the DynamicQuantizeLinear's fp32 input; replace MatMul input with fp32 act cast to fp16;
#   remove DynQuant + Cast/Sub de-quant + Cast fp32->fp16 chain.
def follow_to_fp32_act(t):
    """return (fp32_act_name, removed_nodes_list) if chain has DynamicQuantizeLinear, else (None, [])"""
    removed=[]; cur=t; guard=0
    while guard<50:
        guard+=1
        n=prod(cur)
        if n is None: return None, removed
        if n.op_type=="DynamicQuantizeLinear":
            # fp32 act is n.input[0]
            removed.append(n)
            return n.input[0], removed
        if n.op_type=="Cast":
            # Cast(int8->fp32) de-quant output: keep going to its input (int8) -> need the DynQuant
            # but Cast(fp32->fp16) is a dtype cast, not de-quant; check input dtype via init
            cur=n.input[0]; continue
        if n.op_type in ("Sub","Mul","Add","DequantizeLinear"):
            # de-quant Cast/Sub: the fp32 act is further back; follow input[0] (the quantized val)
            cur=n.input[0]; continue
        # not a quant/de-quant node: could be the fp32 act itself (no DynQuant upstream)
        return None, removed
    return None, removed

# Simpler robust: directly handle the known pattern MatMul input = Cast(fp32->fp16) <- Sub(fp32) <- Cast(int8->fp32) <- DynQuant(fp32)
def strip_dynquant_for_matmul(mm, idx):
    a = mm.input[idx]
    # optional Cast(fp32->fp16)
    n = prod(a)
    if n is not None and n.op_type=="Cast":
        # check if the Cast's input eventually leads to DynQuant; if the Cast is fp32->fp16 and its input has DynQuant
        a_inner = n.input[0]
        # find DynQuant upstream of a_inner
        act, removed = follow_to_fp32_act(a_inner)
        if act is None: return False
        # replace MatMul input with fp32 act cast to fp16
        co=f"_fp16act{abs(hash(mm.output[0]+str(idx)))%10**8}"
        g.node.append(helper.make_node("Cast",[act],[co],to=TensorProto.FLOAT16))
        mm.input[idx]=co
        for r in removed:
            if r in g.node: g.node.remove(r)
        if n in g.node: g.node.remove(n)
        return True
    return False

n_stripped=0
for mm in [n for n in g.node if n.op_type=="MatMul"]:
    for idx in (0,1):
        if strip_dynquant_for_matmul(mm, idx): n_stripped+=1
        else:
            # direct: MatMul input IS the DynQuant chain (no fp32->fp16 Cast wrapper)
            a = mm.input[idx]
            act, removed = follow_to_fp32_act(a)
            if act is not None:
                co=f"_fp16act{abs(hash(mm.output[0]+str(idx)))%10**8}"
                g.node.append(helper.make_node("Cast",[act],[co],to=TensorProto.FLOAT16))
                mm.input[idx]=co
                for r in removed:
                    if r in g.node: g.node.remove(r)
                n_stripped+=1
print("MatMul inputs stripped of DynQuant:", n_stripped, flush=True)
print("remaining DynQuant:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)
print("int8 inits left:", sum(1 for i in g.initializer if i.data_type in (TensorProto.INT8,TensorProto.UINT8)), flush=True)

# prune dead nodes/inits (int8 quant params from removed DynQuant)
producer2={}
for n in g.node:
    for o in n.output: producer2[o]=n
needed=set(); queue=[o.name for o in g.output]; seen=set()
while queue:
    t=queue.pop()
    if t in seen: continue
    seen.add(t); n=producer2.get(t)
    if n is not None:
        needed.add(id(n))
        for inp in n.input:
            if inp not in seen: queue.append(inp)
for n in list(g.node):
    if id(n) not in needed: g.node.remove(n)
needed_inits=set()
node_by_id={id(n):n for n in g.node}
for nid in needed:
    for inp in node_by_id[nid].input:
        if inp in init_by_name: needed_inits.add(inp)
graph_in={i.name for i in g.input}; graph_out={o.name for o in g.output}
for i in list(g.initializer):
    if i.name not in needed_inits and i.name not in graph_in and i.name not in graph_out:
        g.initializer.remove(i)
print("int8 inits after prune:", sum(1 for i in g.initializer if i.data_type in (TensorProto.INT8,TensorProto.UINT8)), flush=True)
print("fp16 inits:", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT16), "fp32 inits:", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT), flush=True)

# robust iterative prune: remove any node with an input not resolvable (not graph input/init/node output)
def resovable(t, inits, node_outs, graph_ins, graph_outs):
    return t in inits or t in node_outs or t in graph_ins or t in graph_outs
for _ in range(20):
    inits = {i.name for i in g.initializer}
    graph_ins = {i.name for i in g.input}; graph_outs = {o.name for o in g.output}
    node_outs = set()
    for n in g.node: node_outs.update(n.output)
    before = len(g.node)
    for n in list(g.node):
        if not all(resovable(i, inits, node_outs, graph_ins, graph_outs) for i in n.input):
            g.node.remove(n)
    if len(g.node) == before: break
print("after iterative prune, nodes:", len(g.node), "DynQuant:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)

# save external (small proto) - clear stale .data first
for ext in (fp16, fp16+".data"):
    if os.path.exists(ext): os.remove(ext)
onnx.save(m, fp16, save_as_external_data=True, all_tensors_to_one_file=True,
          location=os.path.basename(fp16)+".data", size_threshold=1024)
print("re-saved fp16 (no DynQuant):", round(os.path.getsize(fp16)/1e6,1), "MB proto", flush=True)

# verify
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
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
    o16 = run(fp16, feeds_for(fp16)); print("fp16 (no DynQuant) LOADS OK", flush=True)
    o0 = run(os.path.join(base, "decoder_fp32_dq.onnx"), feeds_for(os.path.join(base, "decoder_fp32_dq.onnx")))
    c = np.corrcoef(o16.reshape(-1), o0.reshape(-1))[0, 1]
    print("fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d" % (c, int(o16[0,-1].argmax()), int(o0[0,-1].argmax())), flush=True)
    print("OUR FP16 VALID:", c > 0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:300], flush=True)
