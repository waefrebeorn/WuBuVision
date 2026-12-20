import os, numpy as np, onnx, onnxruntime as ort, tempfile
# Windows: NamedTemporaryFile keeps handle open -> onnx.load(path) PermissionError.
# Return a lightweight object with a valid closed-file path (body I/O uses tmpfile.name, not the handle).
_orig_ntf = tempfile.NamedTemporaryFile
class _NTF:
    def __init__(self, *a, **k):
        k["delete"] = False
        f = _orig_ntf(*a, **k)
        self.name = f.name
        f.close()
    def __enter__(self): return self
    def __exit__(self, *a):
        try: os.unlink(self.name)
        except OSError: pass
tempfile.NamedTemporaryFile = _NTF
from onnxconverter_common import float16
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
fp16 = os.path.join(base, "decoder_fp16.onnx")
print("casting fp32-dq -> fp16 via model_path (external + disable_shape_infer + Cast patch)...", flush=True)
m16 = float16.convert_float_to_float16_model_path(src, keep_io_types=True)
for n in m16.graph.node:
    if n.op_type=="Cast":
        for a in n.attribute:
            if a.name=="to" and a.i==onnx.TensorProto.FLOAT: a.i=onnx.TensorProto.FLOAT16
try:
    from onnx import topological_sort; m16 = topological_sort(m16)
except Exception: pass
onnx.save(m16, fp16, save_as_external_data=True, all_tensors_to_one_file=True,
          location=os.path.basename(fp16)+".data", size_threshold=1024)
print("fp16 saved:", round(os.path.getsize(fp16)/1e6,1), "MB proto + .data", flush=True)
# verify
inp = np.fromfile(os.path.join(base,"first_in.bin"),dtype=np.float32).reshape(1,-1,2048)
from onnx import shape_inference
def feeds_for(f):
    si=shape_inference.infer_shapes(onnx.load(f))
    feeds={"inputs_embeds":inp}
    for i in si.graph.input:
        if i.name in feeds: continue
        if i.type.HasField("tensor_type") and i.type.tensor_type.elem_type==onnx.TensorProto.FLOAT:
            dims=[d.dim_value if d.HasField("dim_value") else 1 for d in i.type.tensor_type.shape.dim]
            feeds[i.name]=np.zeros(dims,dtype=np.float32)
    return feeds
def run(f,feeds):
    s=ort.InferenceSession(f,providers=["CPUExecutionProvider"]); return s.run(None,feeds)[0]
try:
    o16=run(fp16, feeds_for(fp16)); print("fp16 LOADS OK", flush=True)
    o0=run(src, feeds_for(src))
    c=np.corrcoef(o16.reshape(-1),o0.reshape(-1))[0,1]
    print("fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d"%(c,int(o16[0,-1].argmax()),int(o0[0,-1].argmax())), flush=True)
    print("FP16 VALID:", c>0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:200], flush=True)
