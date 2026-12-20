import os, numpy as np, onnx, gc, tempfile
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference
# Windows temp monkeypatch for model_path
_orig_ntf = tempfile.NamedTemporaryFile
class _NTF:
    def __init__(self, *a, **k):
        k["delete"] = False
        f = _orig_ntf(*a, **k); self.name = f.name; f.close()
    def __enter__(self): return self
    def __exit__(self, *a):
        try: os.unlink(self.name)
        except OSError: pass
tempfile.NamedTemporaryFile = _NTF
from onnxconverter_common import float16

base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")   # int8 weights + DynQuant, fp32 compute
fp16 = os.path.join(base, "decoder_fp16.onnx")     # our clean fp16 (external, small proto)

# --- 1) regenerate model_path output: fp16 compute + fp16 weights + 73 DynQuant (external, small proto) ---
print("step 1: model_path cast fp32-dq -> fp16 (external, small proto)...", flush=True)
m16 = float16.convert_float_to_float16_model_path(src, keep_io_types=True)
for n in m16.graph.node:
    if n.op_type=="Cast":
        for a in n.attribute:
            if a.name=="to" and a.i==TensorProto.FLOAT: a.i=TensorProto.FLOAT16
try:
    from onnx import topological_sort; m16 = topological_sort(m16)
except Exception: pass
# clean stale
for ext in (fp16, fp16+".data"):
    if os.path.exists(ext): os.remove(ext)
onnx.save(m16, fp16, save_as_external_data=True, all_tensors_to_one_file=True,
          location=os.path.basename(fp16)+".data", size_threshold=1024)
# capture m16 initializers BEFORE stripping (for adding back orphaned scales/zps later)
m16_inits = {i.name: i for i in m16.graph.initializer}
del m16; gc.collect()
print("model_path output saved (fp16 compute + fp16 weights + 73 DynQuant)", flush=True)

# --- 2) strip the 73 DynamicQuantizeLinear (int8 activations) -> fp32 act cast to fp16 for fp16 MatMul ---
m = onnx.load(fp16); g = m.graph
node_by_out={}; init_by_name={}
for n in g.node:
    for o in n.output: node_by_out[o]=n
for i in g.initializer: init_by_name[i.name]=i
def prod(n): return node_by_out.get(n)

def follow_to_dynquant(t):
    """follow input back through Cast/Sub/DequantizeLinear to a DynamicQuantizeLinear; return (dq_node, removed_chain) or (None,[])"""
    removed=[]; cur=t; guard=0
    while guard<60:
        guard+=1
        n=prod(cur)
        if n is None: return None, removed
        if n.op_type=="DynamicQuantizeLinear":
            removed.append(n); return n, removed
        if n.op_type in ("Cast","Sub","Mul","Add","DequantizeLinear"):
            removed.append(n)  # the de-quant chain nodes
            cur=n.input[0]; continue
        return None, removed  # reached a non-quant node (the fp32 act)
    return None, removed

n_stripped=0
for mm in [n for n in g.node if n.op_type=="MatMul"]:
    for idx in (0,1):
        a=mm.input[idx]
        # follow back through the full chain (incl. leading Cast fp32->fp16) to the DynQuant
        dq, chain = follow_to_dynquant(a)
        if dq is not None:
            fp32act = dq.input[0]  # the clean fp32 activation
            co=f"_fp16act{abs(hash(mm.output[0]+str(idx)))%10**8}"
            g.node.append(helper.make_node("Cast",[fp32act],[co],to=TensorProto.FLOAT16))
            mm.input[idx]=co
            # KEEP the DynQuant node (its scale/zp outputs feed the int8 weight de-quant Mul nodes).
            # The model_path cast made its input fp16 (invalid for DynQuant which needs fp32) -> insert Cast fp16->fp32 before DynQuant,
            # and its scale/zp OUTPUTS are cast to fp16 (invalid - must be fp32) -> change those Casts to fp32.
            dq_in = dq.input[0]
            inp_prod = prod(dq_in)
            cur_fp16 = False
            if inp_prod is not None and inp_prod.op_type=="Cast":
                for a2 in inp_prod.attribute:
                    if a2.name=="to" and a2.i==TensorProto.FLOAT16:
                        cur_fp16 = True
            elif inp_prod is None:
                if dq_in in init_by_name and init_by_name[dq_in].data_type==TensorProto.FLOAT16:
                    cur_fp16 = True
            else:
                # producer is a node outputting fp16 (model_path cast) -> the DynQuant input is fp16
                cur_fp16 = True
            if cur_fp16:
                # insert Cast fp16->fp32 before the DynQuant; repoint the DynQuant input to it
                f32out = f"_dquant_fp32{abs(hash(dq.name+str(idx)))%10**8}"
                g.node.append(helper.make_node("Cast",[dq_in],[f32out],to=TensorProto.FLOAT))
                dq.input[0]=f32out
            # ensure the DynQuant's scale/zp outputs are fp32 (spec: same as input fp32); the model_path cast made them fp16
            for oi in (1,2):
                if oi < len(dq.output):
                    o=dq.output[oi]
                    p=prod(o)
                    if p is not None and p.op_type=="Cast":
                        for a2 in p.attribute:
                            if a2.name=="to" and a2.i==TensorProto.FLOAT16:
                                for a2 in p.attribute:
                                    if a2.name=="to": a2.i=TensorProto.FLOAT
                    # if the output is directly fp16 (no Cast, model_path changed output type), insert fp16->fp32 after DynQuant and repoint consumers
                    else:
                        # check if o is fp16: it's the DynQuant output; model_path output has fp16 outputs -> insert Cast fp16->fp32
                        f32out=f"_dqscale_fp32{abs(hash(o+str(idx)))%10**8}"
                        g.node.append(helper.make_node("Cast",[o],[f32out],to=TensorProto.FLOAT))
                        for n3 in g.node:
                            for j,inn in enumerate(n3.input):
                                if inn==o: n3.input[j]=f32out
            # remove the Cast/Sub de-quant chain BETWEEN the DynQuant output and the MatMul input (the int8 activation de-quant)
            # but KEEP the DynQuant node (scale/zp outputs feed the Mul nodes)
            for r in chain:
                if r in g.node and r is not dq: g.node.remove(r)
            n_stripped+=1
print("DynQuant stripped from MatMul inputs:", n_stripped, flush=True)
print("remaining DynQuant:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)

# --- 3) prune (reachability from outputs, PRESERVE logits) ---
producer2={}
for n in g.node:
    for o in n.output: producer2[o]=n
needed=set(); queue=[o.name for o in g.output]; seen=set()
while queue:
    t=queue.pop()
    if t in seen: continue
    seen.add(t); n=producer2.get(t)
    if n is not None and id(n) not in needed:
        needed.add(id(n))
        for inp in n.input:
            if inp not in seen: queue.append(inp)
for n in list(g.node):
    if id(n) not in needed: g.node.remove(n)
needed_inits=set()
for nid in needed:
    for inp in producer2_inv.get(nid, []) if False else []: pass
node_by_id={id(n):n for n in g.node}
for nid in needed:
    for inp in node_by_id[nid].input:
        if inp in init_by_name: needed_inits.add(inp)
graph_in={i.name for i in g.input}; graph_out={o.name for o in g.output}
for i in list(g.initializer):
    if i.name not in needed_inits and i.name not in graph_in and i.name not in graph_out:
        g.initializer.remove(i)
print("after prune: nodes", len(g.node), "DynQuant", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"),
      "int8 inits", sum(1 for i in g.initializer if i.data_type in (TensorProto.INT8,TensorProto.UINT8)),
      "fp16 inits", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT16), flush=True)

# add back orphaned initializers referenced by live nodes but not defined (copy from the fp32-dq = src)
src_inits2 = {i.name: i for i in onnx.load(src).graph.initializer}
_node_outs1=set()
for n in g.node: _node_outs1.update(n.output)
_graph_ins1={i.name for i in g.input}; _graph_outs1={o.name for o in g.output}
_cur_inits={i.name for i in g.initializer}
added=0
for n in g.node:
    for i in n.input:
        if i not in _node_outs1 and i not in _graph_ins1 and i not in _graph_outs1 and i not in _cur_inits:
            if i in src_inits2:
                g.initializer.append(src_inits2[i]); _cur_inits.add(i); added+=1
print("added back orphaned inits (from m16):", added, flush=True)
# diagnostic: is the scale in m16_inits? is the Mul node in g?
_scale='/transformer/h.0/ln/Add_1_output_0_scale'
print("DIAG scale in m16_inits:", _scale in m16_inits, "| in g inits:", _scale in {i.name for i in g.initializer}, flush=True)
_mul=[n for n in g.node if "quant_scales_mul" in (n.name or "")]
print("DIAG quant_scales_mul nodes in g:", len(_mul), flush=True)
for n in _mul[:2]:
    print("   ", n.op_type, n.name, "in:", n.input, flush=True)

# iteratively remove DEAD nodes (not reachable from outputs via upstream producers) - cascades clean, live preserved
from collections import deque
def _reach_upstream(g):
    _prod={}
    for n in g.node:
        for o in n.output: _prod[o]=n
    _seen=set(); _dq=deque([o.name for o in g.output])
    while _dq:
        t=_dq.popleft()
        if t in _seen: continue
        _seen.add(t)
        n=_prod.get(t)
        if n is not None:
            for i in n.input: _dq.append(i)
    return _seen
for _ in range(60):
    _seen=_reach_upstream(g)
    before=len(g.node)
    for n in list(g.node):
        if any(o in _seen for o in n.output): continue  # keep live nodes
        g.node.remove(n)  # dead node - remove
    if len(g.node)==before: break
print("after iterative dead-node removal: nodes", len(g.node), flush=True)

# --- 4) save external (small proto) - clear stale .data first ---
for ext in (fp16, fp16+".data"):
    if os.path.exists(ext): os.remove(ext)
onnx.save(m, fp16, save_as_external_data=True, all_tensors_to_one_file=True,
          location=os.path.basename(fp16)+".data", size_threshold=1024)
print("clean fp16 saved:", round(os.path.getsize(fp16)/1e6,1), "MB proto", flush=True)
del m; gc.collect()

# --- 5) verify vs fp32-dq ---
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
    o16 = run(fp16, feeds_for(fp16)); print("clean fp16 LOADS OK", flush=True)
    o0 = run(src, feeds_for(src))
    c = np.corrcoef(o16.reshape(-1), o0.reshape(-1))[0, 1]
    print("clean fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d" % (c, int(o16[0,-1].argmax()), int(o0[0,-1].argmax())), flush=True)
    print("OUR FP16 VALID:", c > 0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:300], flush=True)
