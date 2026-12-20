import os, numpy as np, onnx
from onnx import helper, TensorProto
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
m = onnx.load(src); g = m.graph
node_by_out={}; init_by_name={}
for n in g.node:
    for o in n.output: node_by_out[o]=n
for i in g.initializer: init_by_name[i.name]=i
def prod(n): return node_by_out.get(n)
def init_of(n): return init_by_name.get(n)
def follow_cast(name):
    x=node_by_out.get(name)
    if x is not None and x.op_type=="Cast" and len(x.input)>=1: return x.input[0]
    return name
def add_fp32_init(fp, tag):
    arr=np.ascontiguousarray(np.asarray(fp,dtype=np.float32)); nm="__fp32_%s"%tag
    g.initializer.append(helper.make_tensor(nm,TensorProto.FLOAT,list(arr.shape),arr)); init_by_name[nm]=g.initializer[-1]; return nm
def rem(n):
    g.node.remove(n)
    for o in list(n.output): node_by_out.pop(o,None)
def pre_w(mm,idx):
    a=mm.input[idx]; sub=prod(a)
    if sub is None or sub.op_type!="Sub": return False
    c0=prod(sub.input[0])
    if c0 is None or c0.op_type!="Cast": return False
    wn=follow_cast(sub.input[0]); zn=follow_cast(sub.input[1])
    wi=init_of(wn); zi=init_of(zn)
    if wi is None or zi is None: return False
    if wi.data_type not in (TensorProto.INT8,TensorProto.UINT8): return False
    dt=np.int8 if wi.data_type==TensorProto.INT8 else np.uint8
    wa=np.frombuffer(wi.raw_data,dtype=dt).astype(np.float32).reshape(list(wi.dims))
    z=np.frombuffer(zi.raw_data,dtype=np.float32) if zi.data_type==TensorProto.FLOAT else np.float32(zi.int32_data[0] if zi.int32_data else 0)
    mm.input[idx]=add_fp32_init(wa-z,"w%d"%abs(hash(list(mm.output)[0]+str(idx))%10**9))
    rem(sub)
    if c0 is not None: rem(c0)
    zc=prod(sub.input[1])
    if zc is not None and zc.op_type=="Cast": rem(zc)
    return True
def strip_a(mm,idx):
    a=mm.input[idx]; dq=prod(a)
    if dq is not None and dq.op_type=="DequantizeLinear":
        D=prod(dq.input[0])
        if D is not None and D.op_type=="DynamicQuantizeLinear":
            mm.input[idx]=D.input[0]; rem(dq); rem(D); return True
        return False
    sub=prod(a)
    if sub is None or sub.op_type!="Sub": return False
    caster=prod(sub.input[0])
    if caster is None or caster.op_type!="Cast": return False
    dq=prod(caster.input[0])
    if dq is not None and dq.op_type=="DynamicQuantizeLinear":
        mm.input[idx]=dq.input[0]; rem(dq); rem(caster); rem(sub); return True
    return False
for mm in [n for n in g.node if n.op_type=="MatMul"]:
    if len(mm.input)>=2: pre_w(mm,1)
for mm in [n for n in g.node if n.op_type=="MatMul"]:
    if len(mm.input)>=1: strip_a(mm,0)
consumers={}
for n in g.node:
    for inn in n.input: consumers.setdefault(inn,[]).append(n)
changed=True; guard=0
while changed and guard<300:
    guard+=1; changed=False
    for D in [n for n in g.node if n.op_type=="DynamicQuantizeLinear"]:
        for o in list(D.output):
            for c in list(consumers.get(o,[])):
                for i,inn in enumerate(c.input):
                    if inn==o: c.input[i]=D.input[0]
        rem(D); changed=True; break
seen=set()
for i in g.initializer:
    if i.name in seen: i.name=i.name+"_d%d"%len(seen)
    seen.add(i.name)

def fresh_serialize(gg):
    mm2=onnx.helper.make_model(gg, opset_imports=[onnx.helper.make_opsetid("", m.opset_import[0].version)])
    try: mm2.SerializeToString(); return True
    except Exception: return False

print("full clean g serializes:", fresh_serialize(g), flush=True)
# remove __fp32_ inits directly (mutate) and retest
n_fp32 = sum(1 for i in g.initializer if i.name.startswith("__fp32_"))
for i in list(g.initializer):
    if i.name.startswith("__fp32_"): g.initializer.remove(i)
print("removed", n_fp32, "__fp32_ inits; serializes:", fresh_serialize(g), flush=True)
