import os, numpy as np, onnx, numpy as np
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

# Pre-dequantize helper: replace Cast(int8_init)->Sub(zp) feeding a MatMul input with a fp32 initializer
def dequant_weight(caster, sub, mm, idx):
    """caster: Cast(int8_init -> fp32? or int8), sub: Sub(caster_out, zp) -> mm.input[idx]"""
    int8_name = caster.input[0]
    # find int8 initializer
    int8_init = None
    for i in g.initializer:
        if i.name == int8_name: int8_init = i; break
    if int8_init is None: return False
    zp_name = sub.input[1]
    zp = None
    for i in g.initializer:
        if i.name == zp_name: zp = i; break
    if zp is None: return False
    # compute fp32 = int8 - zp
    a = np.frombuffer(int8_init.raw_data, dtype=np.int8).astype(np.float32)
    z = np.frombuffer(zp.raw_data, dtype=np.float32) if zp.data_type == onnx.TensorProto.FLOAT else np.float32(zp.int32_data[0] if zp.int32_data else 0)
    # zp may be scalar
    if z.ndim == 0:
        fp = (a - float(z)).astype(np.float32)
    else:
        fp = (a - z.astype(np.float32)).astype(np.float32)
    from onnx import helper, TensorProto
    new_init = helper.make_tensor("__wfp32_"+str(abs(hash(mm.output+str(idx)))%10**9), TensorProto.FLOAT, list(int8_init.dims), fp.tobytes())
    # replace mm input with new initializer
    mm.input[idx] = new_init.name
    g.initializer.append(new_init)
    # remove caster + sub
    g.node.remove(caster); g.node.remove(sub)
    return True

def strip_dynquant_into(mm, idx):
    """mm.input[idx] = Sub(Cast(DynQuant_out), zp) -> rewire to fp32 activation (DynQuant input), remove chain"""
    a = mm.input[idx]
    sub = prod(a)
    if sub is None or sub.op_type != "Sub": return False
    caster = prod(sub.input[0])
    if caster is None or caster.op_type != "Cast": return False
    dq = prod(caster.input[0])
    if dq is None or dq.op_type != "DynamicQuantizeLinear": return False
    mm.input[idx] = dq.input[0]   # fp32 activation
    g.node.remove(dq); g.node.remove(caster); g.node.remove(sub)
    return True

def strip_dequant_into(mm, idx):
    """mm.input[idx] = DequantizeLinear(DynQuant.quantized, scale, zp) -> rewire to fp32 activation, remove chain"""
    a = mm.input[idx]
    dq = prod(a)
    if dq is None or dq.op_type != "DequantizeLinear": return False
    # find the DynamicQuantizeLinear that produced dq.input[0] (quantized)
    src = dq.input[0]
    for D in g.node:
        if D.op_type == "DynamicQuantizeLinear" and src in D.output:
            mm.input[idx] = D.input[0]   # fp32 activation
            g.node.remove(D)
            # remove the DequantizeLinear
            g.node.remove(dq)
            return True
    return False

# --- pre-pass: rewire every DequantizeLinear(DynQuant.quantized, scale, zp) to the fp32 source ---
def strip_all_dequant():
    n = 0
    for dq in list(op("DequantizeLinear")):
        src = dq.input[0]
        for D in g.node:
            if D.op_type == "DynamicQuantizeLinear" and src in D.output:
                # rewire all consumers of dq to D.input[0] (fp32 activation)
                for c in g.node:
                    for i, inn in enumerate(c.input):
                        if inn == dq.output[0]:
                            c.input[i] = D.input[0]
                g.node.remove(dq)
                g.node.remove(D)
                n += 1
                break
    return n

print("dequant chains rewired to fp32:", strip_all_dequant(), flush=True)

# --- process every MatMul input ---
for mm in list(op("MatMul")):
    for idx in (0, 1):
        if idx >= len(mm.input): continue
        a = mm.input[idx]
        # DequantizeLinear(DynQuant.quantized, scale, zp) -> fp32 activation
        if strip_dequant_into(mm, idx):
            continue
        sub = prod(a)
        if sub is None or sub.op_type != "Sub": continue
        caster = prod(sub.input[0])
        if caster is None or caster.op_type != "Cast": continue
        src_name = caster.input[0]
        src_prod = prod(src_name)
        if src_prod is not None and src_prod.op_type == "DynamicQuantizeLinear":
            strip_dynquant_into(mm, idx)   # activation roundtrip
        elif src_prod is None:
            # int8 weight initializer -> pre-dequantize
            dequant_weight(caster, sub, mm, idx)

# --- handle remaining DynQuant consumers that are NOT MatMul inputs (e.g. layernorm scale _scale) ---
# for each DynQuant D, rewire its de-quant chain consumer to the fp32 source
changed = True
guard = 0
while changed and guard < 200:
    guard += 1
    changed = False
    for D in list(op("DynamicQuantizeLinear")):
        od = D.output[0]
        # find consumer chain: od -> Cast -> Sub -> consumer (or od -> consumer directly)
        caster = prod(od)
        if caster is not None and caster.op_type == "Cast":
            sub = prod(caster.output[0])
            if sub is not None and sub.op_type == "Sub":
                # rewire sub's consumer to fp32 source (D.input[0])
                for n in g.node:
                    if sub.output[0] in n.input:
                        for i,inn in enumerate(n.input):
                            if inn == sub.output[0]:
                                n.input[i] = D.input[0]
                        # remove caster+sub+D
                        g.node.remove(caster); g.node.remove(sub); g.node.remove(D)
                        changed = True; break
                if changed: break
            else:
                # cast output used directly (fp32?) — unlikely; skip
                pass
        else:
            # DynQuant output used directly as fp32? unlikely; remove D and rewire consumers to input
            for n in g.node:
                if od in n.input:
                    for i,inn in enumerate(n.input):
                        if inn == od: n.input[i] = D.input[0]
                    g.node.remove(D); changed = True; break
            if changed: break

print("done cleaning, remaining DynamicQuantizeLinear:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)
onnx.save(m, clean)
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
