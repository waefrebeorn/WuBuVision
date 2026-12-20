import os, numpy as np, onnx, onnxruntime as ort, tempfile
from onnx import TensorProto, helper, numpy_helper, shape_inference
# Windows: NamedTemporaryFile keeps handle open -> onnx.load(path) PermissionError.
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
src = os.path.join(base, "decoder_fp32_dq.onnx")   # int8 weights, fp32 compute
mixed = os.path.join(base, "_mixed_fp16w.onnx")    # int8 de-quantized to fp16 weights (0 int8)
fp16 = os.path.join(base, "decoder_fp16.onnx")

print("step 1: de-quantize int8 weights -> fp16 in-graph (0 int8), save mixed external...", flush=True)
m = onnx.load(src)
g = m.graph
# find int8 initializers (weight params) used by MatMulInteger / de-quant chains
# The fp32-dq has int8 weights via MatMul+Cast/Sub (dequant_mi=0). De-quantize ALL int8 inits to fp16.
int8_inits = {i.name: i for i in g.initializer if i.data_type == TensorProto.INT8}
print("int8 inits:", len(int8_inits), flush=True)
# Cast each int8 weight -> fp16 (weight de-quant is int8 -> fp16; the fp32 MatMulSub chain stays fp32 compute)
cast_nodes = []
for name, i in int8_inits.items():
    arr = numpy_helper.to_array(i)
    w16 = arr.astype(np.float16)
    t = helper.make_tensor(name+"_fp16", TensorProto.FLOAT16, list(w16.shape), w16)
    g.initializer.append(t)
    cast_nodes.append(helper.make_node("Cast", [name], [name+"_fp16"], to=TensorProto.FLOAT16, name="dq_"+name))
# replace consumers of int8 weights: the Cast/Sub de-quant (Cast int8->fp32 feeding Sub fp32 zp)
# The fp32-dq int8 de-quant: Cast(int8->fp32) then Sub(zp fp32) then MatMul fp32. 
# We de-quantize the WEIGHT to fp16 and change the Cast/Sub to fp16 for the weight path.
# Simpler robust: keep compute fp32, but make int8 weights fp16 AND cast their de-quant to fp16.
# Patch Cast(int8->fp32) that feeds Sub(fp32 zp) to Cast(int8->fp16) and Sub(fp32 zp)->Sub(fp16 zp).
# Find Cast nodes producing fp32 from int8 inputs that feed Sub
for n in list(g.node):
    if n.op_type == "Cast":
        for a in n.attribute:
            if a.name == "to" and a.i == TensorProto.FLOAT:
                inp = n.input[0]
                init = next((x for x in g.initializer if x.name == inp), None)
                if init is not None and init.data_type == TensorProto.INT8:
                    # change this Cast to fp16
                    for a in n.attribute:
                        if a.name == "to": a.i = TensorProto.FLOAT16
                    # find its consumer Sub (fp32 zp) and patch zp to fp16
                    for c in g.node:
                        if c.op_type == "Sub" and n.output[0] in c.input:
                            for j, ci in enumerate(c.input):
                                if ci == n.output[0]: continue
                                zi = next((x for x in g.initializer if x.name == ci), None)
                                if zi is not None and zi.data_type == TensorProto.FLOAT:
                                    za = numpy_helper.to_array(zi).astype(np.float16)
                                    for x in list(g.initializer):
                                        if x.name == ci:
                                            g.initializer.remove(x)
                                            g.initializer.append(numpy_helper.from_array(za, ci))
                                    for a in c.attribute:
                                        pass
print("int8 de-quant to fp16 done; saving mixed external...", flush=True)
onnx.save(m, mixed, save_as_external_data=True, all_tensors_to_one_file=True,
          location=os.path.basename(mixed)+".data", size_threshold=1024)
print("mixed saved:", round(os.path.getsize(mixed)/1e6,1), "MB proto + .data", flush=True)

print("step 2: parakeet model_path cast fp32 compute -> fp16 (external, small proto)...", flush=True)
m16 = float16.convert_float_to_float16_model_path(mixed, keep_io_types=True)
for n in m16.graph.node:
    if n.op_type == "Cast":
        for a in n.attribute:
            if a.name == "to" and a.i == TensorProto.FLOAT: a.i = TensorProto.FLOAT16
try:
    from onnx import topological_sort; m16 = topological_sort(m16)
except Exception: pass
onnx.save(m16, fp16, save_as_external_data=True, all_tensors_to_one_file=True,
          location=os.path.basename(fp16)+".data", size_threshold=1024)
print("OUR fp16 saved:", round(os.path.getsize(fp16)/1e6,1), "MB proto + .data", flush=True)

print("step 3: verify vs fp32-dq...", flush=True)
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
    s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
    return s.run(None, feeds)[0]
try:
    o16 = run(fp16, feeds_for(fp16)); print("fp16 LOADS OK", flush=True)
    o0 = run(src, feeds_for(src))
    c = np.corrcoef(o16.reshape(-1), o0.reshape(-1))[0, 1]
    print("fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d" % (c, int(o16[0,-1].argmax()), int(o0[0,-1].argmax())), flush=True)
    print("FP16 VALID:", c > 0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:200], flush=True)
