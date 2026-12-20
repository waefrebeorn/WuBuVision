import os, numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto, numpy_helper, shape_inference
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
fp16 = os.path.join(base, "decoder_fp16.onnx")
m = onnx.load(fp16)
g = m.graph
inits = {i.name: i for i in g.initializer}
def dtype_of(name):
    if name in inits: return inits[name].data_type
    for n in g.node:
        if name in n.output:
            # infer: check node inputs/outputs for Cast etc; default fp16 for weights
            return None
    return None
# find dtype mismatches: nodes whose inputs have differing dtypes among initializers / known fp16
print("scanning for dtype mismatches (fp16 Cast feeding fp32 Sub/MatMul)...", flush=True)
fixed = 0
for n in g.node:
    if n.op_type in ("Sub","MatMul","Add","Mul","Cast","DequantizeLinear","MatMulInteger"):
        # gather input dtypes
        dtypes = []
        for inp in n.input:
            if inp in inits: dtypes.append(inits[inp].data_type)
            else: dtypes.append(None)
        # if any fp16 and any fp32 among inits -> mismatch
        if TensorProto.FLOAT16 in dtypes and TensorProto.FLOAT in dtypes:
            # patch: make the fp32 initializer fp16 (or cast node)
            print("MISMATCH in", n.op_type, n.name, "inits:", [ (i, dtypes[j]) for j,i in enumerate(n.input) if dtypes[j] is not None], flush=True)
            # cast all fp32 inits feeding this node to fp16
            for j, inp in enumerate(n.input):
                if inp in inits and inits[inp].data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(inits[inp]).astype(np.float16)
                    for x in list(g.initializer):
                        if x.name == inp:
                            g.initializer.remove(x)
                            g.initializer.append(numpy_helper.from_array(arr, inp))
                    fixed += 1
print("fixed fp32 inits -> fp16:", fixed, flush=True)
onnx.save(m, fp16, save_as_external_data=True, all_tensors_to_one_file=True,
          location=os.path.basename(fp16)+".data", size_threshold=1024)
print("re-saved fp16:", round(os.path.getsize(fp16)/1e6,1), "MB proto", flush=True)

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
    s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
    return s.run(None, feeds)[0]
try:
    o16 = run(fp16, feeds_for(fp16)); print("fp16 LOADS OK", flush=True)
    o0 = run(os.path.join(base, "decoder_fp32_dq.onnx"), feeds_for(os.path.join(base, "decoder_fp32_dq.onnx")))
    c = np.corrcoef(o16.reshape(-1), o0.reshape(-1))[0, 1]
    print("fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d" % (c, int(o16[0,-1].argmax()), int(o0[0,-1].argmax())), flush=True)
    print("FP16 VALID:", c > 0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:300], flush=True)
