import os, numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto, numpy_helper, shape_inference
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
fp16 = os.path.join(base, "decoder_fp16.onnx")
m = onnx.load(fp16)
g = m.graph
inits = {i.name: i for i in g.initializer}
out2in = {}
for n in g.node:
    for o in n.output: out2in[o] = n
def dt(name):
    if name in inits: return inits[name].data_type
    # trace through Cast
    n = out2in.get(name)
    if n is not None and n.op_type=="Cast":
        for a in n.attribute:
            if a.name=="to": return a.i
    return None
# find /dqy_1 and trace
print("nodes mentioning dqy:", [n.name for n in g.node if n.name and 'dqy' in (n.name or '').lower()][:10], flush=True)
# find the node producing /dqy_1
for n in g.node:
    if '/dqy_1' in n.output or any('/dqy_1' in o for o in n.output):
        print("producer of /dqy_1:", n.op_type, n.name, "in:", n.input, "out:", n.output, flush=True)
        for a in n.attribute:
            if a.name in ("to","axis"): print("   attr", a.name, a.i, flush=True)
        # consumers
        for c in g.node:
            if '/dqy_1' in c.input:
                print("   consumer:", c.op_type, c.name, "in:", c.input, flush=True)
                # check consumer input dtypes
                for ci in c.input:
                    print("      in", ci, "dtype", dt(ci), flush=True)
# full load error
inp = np.fromfile(os.path.join(base, "first_in.bin"), dtype=np.float32).reshape(1, -1, 2048)
try:
    s = ort.InferenceSession(fp16, providers=["CPUExecutionProvider"])
    print("loads OK", flush=True)
except Exception as e:
    print("LOAD ERROR:", str(e)[:600], flush=True)
