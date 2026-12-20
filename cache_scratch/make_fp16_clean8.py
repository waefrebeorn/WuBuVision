import os, numpy as np, onnx
from onnx import helper, TensorProto
from onnxconverter_common import float16
base = r"C:\Users\eman5\wubu\repos\WuBuVision\cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
clean = os.path.join(base, "decoder_fp32_clean.onnx")
fp16 = os.path.join(base, "decoder_fp16.onnx")

m = onnx.load(src); g = m.graph
def op(o): return [n for n in g.node if n.op_type == o]
def prod(name):
    for n in g.node:
        if name in n.output: return n
    return None
def init_of(name):
    for i in g.initializer:
        if i.name == name: return i
    return None
def follow_cast(name):
    """if name is a Cast output, return its input[0] (the real tensor)."""
    n = prod(name)
    if n is not None and n.op_type == "Cast" and len(n.input) >= 1:
        return n.input[0]
    return name

def add_fp32_init(fp_arr, tag):
    nm = "__fp32_%s" % tag
    arr = np.asarray(fp_arr, dtype=np.float32)
    g.initializer.append(helper.make_tensor(nm, TensorProto.FLOAT, list(arr.shape), arr))
    return nm

def pre_dequant_weight(mm, idx):
    """mm.input[idx] = Sub(Cast(int8_w), Cast(zp)) or Sub(Cast(int8_w), zp_init) -> fp32 initializer."""
    a = mm.input[idx]
    sub = prod(a)
    if sub is None or sub.op_type != "Sub": return False
    # operand 0: Cast of int8 weight
    c0 = prod(sub.input[0])
    if c0 is None or c0.op_type != "Cast": return False
    w_name = follow_cast(sub.input[0])   # int8 weight tensor (initializer or computed)
    # operand 1: zero point (initializer or Cast of it)
    z_name = follow_cast(sub.input[1])
    w_init = init_of(w_name); z_init = init_of(z_name)
    if w_init is None or z_init is None: return False
    # must be int8 weight (or uint8) and numeric zp
    if w_init.data_type not in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8): return False
    wa = np.frombuffer(w_init.raw_data, dtype=np.int8 if w_init.data_type==onnx.TensorProto.INT8 else np.uint8).astype(np.float32).reshape(list(w_init.dims))
    if z_init.data_type == onnx.TensorProto.FLOAT:
        z = np.frombuffer(z_init.raw_data, dtype=np.float32)
    else:
        z = np.float32(z_init.int32_data[0] if z_init.int32_data else 0)
    fp = wa - z
    newnm = add_fp32_init(fp, "w"+str(abs(hash(list(mm.output)[0]+str(idx)))%10**9))
    mm.input[idx] = newnm
    # remove the Cast/Sub and their now-dead producers (Cast int8, Cast zp)
    g.node.remove(sub)
    if c0 is not None: g.node.remove(c0)
    # remove Cast of zp if it existed and is now unreferenced
    if prod(sub.input[1]) is not None and prod(sub.input[1]).op_type == "Cast":
        g.node.remove(prod(sub.input[1]))
    return True

def strip_act_dynquant(mm, idx):
    """mm.input[idx] = DequantizeLinear(DynQuant.quantized, scale, zp) or Sub(Cast(DynQuant_out),zp) -> fp32 activation."""
    a = mm.input[idx]
    dq = prod(a)
    if dq is not None and dq.op_type == "DequantizeLinear":
        src = dq.input[0]
        for D in g.node:
            if D.op_type == "DynamicQuantizeLinear" and src in D.output:
                mm.input[idx] = D.input[0]
                g.node.remove(dq); g.node.remove(D); return True
        return False
    sub = prod(a)
    if sub is None or sub.op_type != "Sub": return False
    caster = prod(sub.input[0])
    if caster is None or caster.op_type != "Cast": return False
    dq = prod(caster.input[0])
    if dq is not None and dq.op_type == "DynamicQuantizeLinear":
        mm.input[idx] = dq.input[0]
        g.node.remove(dq); g.node.remove(caster); g.node.remove(sub); return True
    return False

# 1) pre-dequantize ALL weights (MatMul B)
nw = 0
for mm in list(op("MatMul")):
    if len(mm.input) >= 2 and pre_dequant_weight(mm, 1): nw += 1
print("weights pre-dequantized:", nw, flush=True)
# 2) strip activation DynQuant (MatMul A)
na = 0
for mm in list(op("MatMul")):
    if len(mm.input) >= 1 and strip_act_dynquant(mm, 0): na += 1
print("activations stripped:", na, flush=True)

# 3) remove any remaining DynamicQuantizeLinear; rewire any surviving consumers (scale/zp Muls/Casts) to fp32 source
#    (after weight pre-dequant, the scale/zp consumers should be dead; rewire defensively)
changed = True; guard = 0
while changed and guard < 300:
    guard += 1; changed = False
    for D in list(op("DynamicQuantizeLinear")):
        od = D.output[0]
        # rewire EVERY consumer of ANY of D's outputs to D.input[0]
        for c in g.node:
            for i, inn in enumerate(c.input):
                if inn == od:
                    c.input[i] = D.input[0]
        g.node.remove(D); changed = True; break

print("remaining DynamicQuantizeLinear:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)

# dedupe initializer names (hash collisions) and validate before save
seen = {}
for i in g.initializer:
    if i.name in seen:
        # rename
        i.name = i.name + "_dup%d" % len(seen)
    seen[i.name] = True
import onnx as _onx
try:
    _onx.checker.check_model(m)
    print("checker: OK", flush=True)
except Exception as _e:
    print("checker WARN:", str(_e)[:200], flush=True)
# rebuild a FRESH model from the cleaned graph (avoids mutate-in-place proto issues)
m2 = _onx.helper.make_model(g, opset_imports=[_onx.helper.make_opsetid("", m.opset_import[0].version)])
m2.ir_version = m.ir_version
m2.producer_name = m.producer_name
m2.doc_string = m.doc_string
_onx.checker.check_model(m2)
print("fresh model checker: OK", flush=True)
_onx.save(m2, clean)
print("clean fp32 saved:", os.path.getsize(clean), flush=True)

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
