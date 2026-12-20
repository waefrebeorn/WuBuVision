import os, numpy as np, onnx
from onnx import TensorProto, numpy_helper
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
fp16 = os.path.join(base, "decoder_fp16.onnx")
m = onnx.load(fp16)
g = m.graph
print("nodes:", len(g.node), flush=True)
from collections import Counter
print("op types:", Counter(n.op_type for n in g.node), flush=True)
print("int8 inits:", sum(1 for i in g.initializer if i.data_type in (TensorProto.INT8, TensorProto.UINT8)), flush=True)
print("fp16 inits:", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT16), flush=True)
print("fp32 inits:", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT), flush=True)
# MatMulInteger?
print("MatMulInteger:", sum(1 for n in g.node if n.op_type=="MatMulInteger"), flush=True)
print("DynamicQuantizeLinear:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)
print("DequantizeLinear:", sum(1 for n in g.node if n.op_type=="DequantizeLinear"), flush=True)
# how are int8 weights referenced? find MatMul with int8 weight init
inits = {i.name: i for i in g.initializer}
mm_int8 = 0
for n in g.node:
    if n.op_type in ("MatMul","MatMulInteger"):
        for inp in n.input[1:]:
            if inp in inits and inits[inp].data_type in (TensorProto.INT8, TensorProto.UINT8):
                mm_int8 += 1
                if mm_int8 <= 3: print("MatMul with int8 weight:", n.op_type, n.name, "weight", inp, "dtype", inits[inp].data_type, flush=True)
print("MatMul/MatMulInteger with int8 weight:", mm_int8, flush=True)
