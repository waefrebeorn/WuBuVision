import os, numpy as np, onnx, gc
from onnx import helper, TensorProto
base = r"C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch"
src = os.path.join(base, "decoder_fp32_dq.onnx")
mixed = os.path.join(base, "decoder_mixed_ext.onnx")   # fp16 weights + fp32 compute (external, small proto)
fp16 = os.path.join(base, "decoder_fp16.onnx")          # our own fp16 (external, small proto)

m = onnx.load(src)
g = m.graph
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
def add_fp16_init(fp, tag):
    arr=np.ascontiguousarray(np.asarray(fp,dtype=np.float16)); nm="__fp16_%s"%tag
    t=helper.make_tensor(nm,TensorProto.FLOAT16,list(arr.shape),arr); t.raw_data=arr.tobytes()
    g.initializer.append(t); init_by_name[nm]=t; return nm
def rem(n):
    g.node.remove(n)
    for o in list(n.output): node_by_out.pop(o,None)
def consumers_of(t):
    return [n for n in g.node if t in n.input]

# --- 1) de-quantize MatMulInteger (int8 matmul) -> fp16 (per-tensor scalar scale/zp) ---
def dequant_mi_fp16(mm):
    if len(mm.input)<6: return False
    x,w,xz,wz,xs,ws = mm.input[0],mm.input[1],mm.input[2],mm.input[3],mm.input[4],mm.input[5]
    def deq(t,z,s,tag):
        c=f"_c{tag}"; cz=f"_cz{tag}"; sub=f"_s{tag}"; mul=f"_m{tag}"
        g.node.append(helper.make_node("Cast",[t],[c],to=TensorProto.FLOAT16))
        g.node.append(helper.make_node("Cast",[z],[cz],to=TensorProto.FLOAT16))
        g.node.append(helper.make_node("Sub",[c,cz],[sub]))
        g.node.append(helper.make_node("Mul",[sub,s],[mul]))  # s stays fp32 -> will be cast in final fp16 pass
        return mul
    dx=deq(x,xz,xs,"a"); dw=deq(w,wz,ws,"b")
    mm_out=f"_mo{abs(hash(mm.name))%10**8}"; g.node.append(helper.make_node("MatMul",[dx,dw],[mm_out]))
    sc=f"_sc{abs(hash(mm.name))%10**8}"; g.node.append(helper.make_node("Mul",[xs,ws],[sc]))
    final=f"_mf{abs(hash(mm.name))%10**8}"; g.node.append(helper.make_node("Mul",[mm_out,sc],[final]))
    for n in consumers_of(mm.output[0]):
        for i,inn in enumerate(n.input):
            if inn==mm.output[0]: n.input[i]=final
    rem(mm); return True
n_mi=0
for mm in [n for n in g.node if n.op_type=="MatMulInteger"]:
    if dequant_mi_fp16(mm): n_mi+=1
print("MatMulInteger -> fp16:", n_mi, flush=True)

# --- 2) MatMul with int8 weight (Cast/Sub de-quant) -> fp16 (fp16 weight + fp16 A) ---
def pre_w_fp16(mm,idx):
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
    mm.input[idx]=add_fp16_init(wa-z,"w%d"%abs(hash(list(mm.output)[0]+str(idx))%10**9))
    rem(sub)
    if c0 is not None: rem(c0)
    zc=prod(sub.input[1])
    if zc is not None and zc.op_type=="Cast": rem(zc)
    # cast the OTHER input (activation) to fp16 so MatMul is fp16
    other = 0 if idx==1 else 1
    if other < len(mm.input):
        oa=mm.input[other]
        if prod(oa) is None or prod(oa).op_type!="Cast":
            co=f"_oa{abs(hash(mm.output[0]))%10**8}"
            g.node.append(helper.make_node("Cast",[oa],[co],to=TensorProto.FLOAT16))
            mm.input[other]=co
    return True
def strip_a_fp16(mm,idx):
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
    if len(mm.input)>=2: pre_w_fp16(mm,1)
for mm in [n for n in g.node if n.op_type=="MatMul"]:
    if len(mm.input)>=1: strip_a_fp16(mm,0)
# remove remaining DynamicQuantizeLinear (consumers -> input[0])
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
print("remaining DynQuant:", sum(1 for n in g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)

# --- 3) reachability prune (remove dead nodes + int8 weights) ---
producer2={}
for n in g.node:
    for o in n.output: producer2[o]=n
needed_node_ids=set(); queue=[o.name for o in g.output]; seen2=set()
while queue:
    t=queue.pop()
    if t in seen2: continue
    seen2.add(t); n=producer2.get(t)
    if n is not None and id(n) not in needed_node_ids:
        needed_node_ids.add(id(n))
        for inp in n.input:
            if inp not in seen2: queue.append(inp)
node_by_id={id(n):n for n in g.node}
for n in list(g.node):
    if id(n) not in needed_node_ids: g.node.remove(n)
needed_init_names=set()
for nid in needed_node_ids:
    for inp in node_by_id[nid].input:
        if inp in init_by_name: needed_init_names.add(inp)
graph_in_names={i.name for i in g.input}; graph_out_names={o.name for o in g.output}
for i in list(g.initializer):
    if i.name not in needed_init_names and i.name not in graph_in_names and i.name not in graph_out_names:
        g.initializer.remove(i)
for i in list(g.initializer):
    if i.data_type in (TensorProto.INT8,TensorProto.UINT8): g.initializer.remove(i)
print("int8 inits left:", sum(1 for i in g.initializer if i.data_type in (TensorProto.INT8,TensorProto.UINT8)), flush=True)
print("fp16 inits:", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT16), "fp32 inits:", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT), flush=True)
tot16=sum(len(i.raw_data) for i in g.initializer if i.data_type==TensorProto.FLOAT16)
tot32=sum(len(i.raw_data) for i in g.initializer if i.data_type==TensorProto.FLOAT)
print("mixed weights: fp16", round(tot16/1e9,2), "GB + fp32", round(tot32/1e9,2), "GB", flush=True)
# diagnostic: check fp16 inits for malformation (size/dims/raw_data mismatch)
bad=0
for i in g.initializer:
    if i.data_type==TensorProto.FLOAT16:
        sz=len(i.raw_data)
        exp=int(np.prod(i.dims))*2 if i.dims else 0
        if sz!=exp:
            bad+=1
            if bad<=5: print("BAD fp16 init:", i.name, "dims", list(i.dims), "raw", sz, "exp", exp, flush=True)
print("malformed fp16 inits:", bad, "of", sum(1 for i in g.initializer if i.data_type==TensorProto.FLOAT16), flush=True)

# --- 3b) rewire: strip leftover int8 de-quant (Cast + Mul by scale) per MatMul; consumer uses the fp16 MatMul output directly ---
_g = m.graph
_prod={o:n for n in _g.node for o in n.output}
_consumers={}
for _n in _g.node:
    for _i in _n.input:
        _consumers.setdefault(_i,[]).append(_n)
_n_rw=0
for _n in list(_g.node):
    if _n.op_type=="Mul" and "quant_output_scale_mul" in (_n.name or ""):
        _cast_out = _n.input[0]
        _cast = _prod.get(_cast_out)
        _fp16_out = _cast.input[0] if (_cast is not None and _cast.op_type=="Cast") else _cast_out
        for _c in _consumers.get(_n.output[0],[]):
            for _k,_inp in enumerate(_c.input):
                if _inp==_n.output[0]: _c.input[_k]=_fp16_out
        if _cast is not None and _cast in _g.node: _g.node.remove(_cast)
        if _n in _g.node: _g.node.remove(_n)
        _n_rw+=1
print("rewired", _n_rw, "de-quant paths to fp16 MatMul output directly", flush=True)

# --- 4) save MIXED (fp16 weights + fp32 compute, 0 int8) with EXTERNAL data (small proto, weights -> .data) ---
# Research (onnx#4394): the 2GB ceiling is the INLINE proto. The in-memory model holds 2.63GB of raw_data;
# manually externalize ALL initializers with raw_data: write raw_data to .data (append, offset/length),
# set EXTERNAL, clear raw_data. NO convert_model_to_external_data (it creates stale offset 0 that onnx.save re-writes).
import os as _os
data_path = _os.path.join(os.path.dirname(mixed), os.path.basename(mixed)+".data")
if _os.path.exists(data_path): _os.remove(data_path)
_offset=0
_offset_map={}; _len_map={}
_abs_data=_os.path.abspath(data_path)
_rel_data=os.path.basename(mixed)+".data"
for t in m.graph.initializer:
    if t.raw_data:  # ALL initializers still holding inline bytes
        ext = t.external_data
        while len(ext)>0: ext.pop()
        e=ext.add(); e.key="location"; e.value=_rel_data
        e2=ext.add(); e2.key="offset"; e2.value=str(_offset)
        e3=ext.add(); e3.key="length"; e3.value=str(len(t.raw_data))
        with open(data_path,"ab") as fh: fh.write(t.raw_data)
        _offset_map[t.name]=_offset; _len_map[t.name]=len(t.raw_data)
        _offset += len(t.raw_data)
        t.data_location=TensorProto.EXTERNAL
        t.raw_data=b""
print("manual externalize done, .data size:", _offset, "bytes", flush=True)
# The in-memory model holds the raw_data (Python clearing doesn't propagate to the serialized proto).
# Build a FRESH model with the same graph (nodes/inputs/outputs) but EXTERNAL initializers (the .data refs),
# so nothing holds 2.63GB inline and it serializes small.
from onnx import helper as _helper, TensorProto as _TP
_mout = onnx.helper.make_model(onnx.helper.make_graph(
    list(g.node), g.name, list(g.input), list(g.output),
    initializer=[], value_info=list(g.value_info),
    doc_string=g.doc_string))
_mout.ir_version = m.ir_version
_mout.opset_import.extend(m.opset_import)
# re-add all initializers as EXTERNAL (name/dims/elem_type from the original, external_data pointing to .data)
for _t in m.graph.initializer:
    _nt = onnx.TensorProto()
    _nt.name = _t.name
    _nt.data_type = _t.data_type
    _nt.dims.extend(_t.dims)
    _nt.data_location = _TP.EXTERNAL
    _ext = _nt.external_data
    while len(_ext)>0: _ext.pop()
    _e=_ext.add(); _e.key="location"; _e.value=os.path.basename(mixed)+".data"
    _e2=_ext.add(); _e2.key="offset"; _e2.value=str(_offset_map.get(_t.name,0))
    _e3=_ext.add(); _e3.key="length"; _e3.value=str(_len_map.get(_t.name,0))
    _mout.graph.initializer.append(_nt)
print("fresh model built: ", len(_mout.graph.initializer), "external initializers, raw_data cleared", flush=True)
with open(mixed, "wb") as _f:
    _f.write(_mout.SerializeToString())
print("mixed external saved:", round(os.path.getsize(mixed)/1e6,1), "MB proto + .data", flush=True)
del m; gc.collect()

# --- 5) cast fp32 compute -> fp16 IN MEMORY (check_fp16_ready=False since 97 weights already fp16), then externalize+save fresh ---
from onnxconverter_common import float16
print("loading external mixed in memory + casting fp32->fp16 (check_fp16_ready=False)...", flush=True)
m = onnx.load(mixed)  # resolves .data -> raw_data in memory (2.63GB)
m16 = float16.convert_float_to_float16(m, check_fp16_ready=False, keep_io_types=False, disable_shape_infer=True)
for n in m16.graph.node:
    if n.op_type=="Cast":
        for a in n.attribute:
            if a.name=="to" and a.i==TensorProto.FLOAT: a.i=TensorProto.FLOAT16
try:
    from onnx import topological_sort
    m16 = topological_sort(m16)
except Exception:
    pass
print("cast done; fp16 inits:", sum(1 for i in m16.graph.initializer if i.data_type==TensorProto.FLOAT16),
      "fp32 inits:", sum(1 for i in m16.graph.initializer if i.data_type==TensorProto.FLOAT), flush=True)

# --- 5a) prune DEAD nodes by reachability from outputs (keep ALL live) + unify mixed input types to fp16 ---
from collections import deque as _deque
_g = m16.graph
_prod={o:n for n in _g.node for o in n.output}
def _reach_up(g):
    _p={o:n for n in g.node for o in n.output}
    _seen=set(); _dq=_deque([o.name for o in g.output])
    while _dq:
        t=_dq.popleft()
        if t in _seen: continue
        _seen.add(t); n=_p.get(t)
        if n is not None:
            for i in n.input: _dq.append(i)
    return _seen
# type unification: cast any fp32 input to fp16 on nodes that otherwise take fp16 (mixed -> fp16)
_fp16=TensorProto.FLOAT16; _fp32=TensorProto.FLOAT
_cnt=[0]
def _replace_input(_n, _old, _new):
    """Append a Cast node producing _new from _old and rebuild _n.input with _old replaced by _new."""
    _cnt[0]+=1
    _new=_i2=new_out=_old+f".to16[{_cnt[0]}]"  # unique to avoid duplicate output names
    _ni=_helper.make_node("Cast",[_old],[new_out],to=_fp16)
    _g.node.append(_ni)
    _new_in=[]
    for _x in _n.input:
        _new_in.append(new_out if _x==_old else _x)
    del _n.input[:]
    for _x in _new_in: _n.input.append(_x)
    return True
# targeted pass: wrap ALL inputs of de-quant scale nodes (*quant_output_scale_mul/_scales_mul) in Cast->fp16
_n_uni=0
for _n in list(_g.node):
    _nm=(_n.name or "")
    if "quant_output_scale_mul" in _nm or "quant_scales_mul" in _nm:
        for _i in list(_n.input):
            if _i=="": continue
            _replace_input(_n,_i,_i+".to16"); _n_uni+=1
print("scale-node inputs cast to fp16:", _n_uni, flush=True)
# cast fp32 OUTPUTS to fp16 (insert Cast after the node, rewire consumer) — keeps I/O fp32 but unifies internal compute
_consumers={}
for _n in _g.node:
    for _i in _n.input:
        _consumers.setdefault(_i,[]).append(_n)
def _replace_output(_n, _old, _new):
    """Append a Cast node _old->_new and rewire consumers of _old to _new."""
    _cnt[0]+=1
    _new=_old+f".out16[{_cnt[0]}]"
    _ni=_helper.make_node("Cast",[_old],[_new],to=_fp16)
    _g.node.append(_ni)
    for _c in _consumers.get(_old,[]):
        for _k,_inp in enumerate(_c.input):
            if _inp==_old: _c.input[_k]=_new
    return True
_fp32=TensorProto.FLOAT; _fp16=TensorProto.FLOAT16
_n_out=0
for _ in range(40):
    _changed=False
    for _n in list(_g.node):
        _otypes=set()
        for _o in _n.output:
            for _ini in _g.initializer:
                if _ini.name==_o: _otypes.add(_ini.data_type)
            if _o in _prod:
                _p=_prod[_o]
                # producer output type: if it's an initializer, handled; else assume fp16 (cast made compute fp16)
                if _p in _g.initializer: _otypes.add(_p.data_type)
        # if this node outputs fp32 and is consumed by a node that takes fp16, cast the output
        if any(o in _consumers for o in _n.output):
            for _o in list(_n.output):
                _c_types=set()
                for _c in _consumers.get(_o,[]):
                    for _i in _c.input:
                        for _ini in _g.initializer:
                            if _ini.name==_i: _c_types.add(_ini.data_type)
                if _fp32 in _otypes and _fp16 in _c_types:
                    _replace_output(_n,_o,_o+".out16"); _changed=True; _n_out+=1
                    break
    if not _changed: break
print("fp32 outputs cast to fp16:", _n_out, flush=True)
# targeted: cast any node output consumed by an fp16-input node that is NOT itself fp16 (present.0.value etc.)
def _node_out_is_fp16(_n, _o):
    # if the producer is a Cast to fp16, or the output is an fp16 initializer, it's fp16
    _p=_prod.get(_o)
    if _p is not None and _p.op_type=="Cast":
        for _a in _p.attribute:
            if _a.name=="to" and _a.i==_fp16: return True
    if _o in _fp16_init_names: return True
    return False
_fp16_init_names={i.name for i in _g.initializer if i.data_type==_fp16}
_n_out2=0
for _ in range(40):
    _changed=False
    for _n in list(_g.node):
        for _o in list(_n.output):
            if _o in _consumers and not _node_out_is_fp16(_n,_o):
                # consumer takes fp16 (has an fp16 initializer input or is a known fp16 op) -> cast output
                _c_fp16=False
                for _c in _consumers.get(_o,[]):
                    for _i in _c.input:
                        if _i in _fp16_init_names: _c_fp16=True
                if _c_fp16:
                    _replace_output(_n,_o,_o+".out16"); _changed=True; _n_out2+=1
                    # rebuild consumers map
                    _consumers={}
                    for _nn in _g.node:
                        for _ii in _nn.input: _consumers.setdefault(_ii,[]).append(_nn)
    if not _changed: break
print("extra fp32 outputs cast to fp16:", _n_out2, flush=True)
# generic pass: cast fp32 initializer inputs to fp16 on nodes that also take fp16
for _ in range(40):
    _changed=False
    for _n in _g.node:
        _types=set()
        for _i in _n.input:
            if _i=="": continue
            for _ini in _g.initializer:
                if _ini.name==_i: _types.add(_ini.data_type)
        if _fp32 in _types and _fp16 in _types:
            for _i in _n.input:
                if _i=="": continue
                for _ini in _g.initializer:
                    if _ini.name==_i and _ini.data_type==_fp32:
                        _replace_input(_n,_i,_i+".to16"); _changed=True; _n_uni+=1; break
                else:
                    if _i in _prod:
                        _replace_input(_n,_i,_i+".to16"); _changed=True; _n_uni+=1; break
    if not _changed: break
# prune dead nodes (reachability from outputs only — keeps all live)
_n_removed=0
for _ in range(80):
    _seen=_reach_up(_g)
    _before=len(_g.node)
    for _n in list(_g.node):
        if any(o in _seen for o in _n.output): continue
        _g.node.remove(_n); _n_removed+=1
    if len(_g.node)==_before: break
print("type-unified inputs:", _n_uni, "pruned dead nodes:", _n_removed, "remaining DynQuant:",
      sum(1 for n in _g.node if n.op_type=="DynamicQuantizeLinear"), flush=True)
# Where nodes (attention mask): cast the CONDITION (0) to bool and the VALUE inputs (1,2) to fp16.
# Skip Where nodes whose output feeds an Expand (int64 shape) — those must stay int64.
_consumers={}
for _n in _g.node:
    for _i in _n.input: _consumers.setdefault(_i,[]).append(_n)
def _feeds_expand(_o):
    for _c in _consumers.get(_o,[]):
        if _c.op_type=="Expand": return True
    return False
# --- 5a) CLEAN type unification: demand pre-scan + forward propagation (single pass, per INTELLECT-4) ---
# demanded type per (node, input position): int64 for int64 shape/indices positions; Where cond->bool, vals->fp16
# (or int64 if feeding Expand); everything else fp16 (compute). Producer output types known upfront (by op).
_INT64_INPUTS={"ConstantOfShape":[0],"Reshape":[1],"Gather":[1],"Split":[2],"Tile":[2],
 "StridedSlice":[5],"Pad":[5],"TopK":[2],"ArgMax":[2],"ArgMin":[2],"CumSum":[2],"Compress":[2],"NonZero":[0]}
_INT64_PRODUCERS={"ConstantOfShape","Shape","Range","Arange"}
_consumersT={}
for _n in _g.node:
    for _i in _n.input: _consumersT.setdefault(_i,[]).append(_n)
def _feeds_expandT(_o): return any(_c.op_type=="Expand" for _c in _consumersT.get(_o,[]))
producer_type={}
for _i in _g.initializer: producer_type[_i.name]=_i.data_type
def _out_typeT(_n):
    if _n.op_type in _INT64_PRODUCERS: return TensorProto.INT64
    if _n.op_type=="Cast":
        for _a in _n.attribute:
            if _a.name=="to": return _a.i
    return _fp16
for _n in _g.node:
    for _o in _n.output: producer_type[_o]=_out_typeT(_n)
def _demandedT(_n,_k):
    _op=_n.op_type
    if _op=="Where":
        if _k==0: return TensorProto.BOOL
        return TensorProto.INT64 if any(_feeds_expandT(_o) for _o in _n.output) else _fp16
    return TensorProto.INT64 if _k in _INT64_INPUTS.get(_op,[]) else _fp16
_cast_n=0
for _n in list(_g.node):  # snapshot: appended Cast nodes must NOT be re-iterated (infinite loop)
    for _k,_i in enumerate(_n.input):
        if _i=="": continue
        _d=_demandedT(_n,_k)
        _pt=producer_type.get(_i)
        if _pt is not None and _pt != _d:
            _cnt[0]+=1; _co=_i+f".d{_cnt[0]}"
            _ci=_helper.make_node("Cast",[_i],[_co],to=_d)
            _g.node.append(_ci)
            _new_in=list(_n.input); _new_in[_k]=_co
            del _n.input[:]
            for _x in _new_in: _n.input.append(_x)
            producer_type[_co]=_d
            _cast_n+=1
print("type unification (demand pre-scan + forward pass) casts:", _cast_n, flush=True)
# attention-mask Where (Where_4): false value would cast int64->fp16 (-inf overflow). Replace false value (input[2]) with fp16 -1000.
for _n in list(_g.node):
    if _n.op_type=="Where" and "Where_4" in (_n.name or ""):
        _old2=_n.input[2] if len(_n.input)>2 else ""
        _cnt[0]+=1; _cn=_old2+f".m16[{_cnt[0]}]"
        _ci=_helper.make_node("Constant",[],[_cn],value=_helper.make_tensor("v",TensorProto.FLOAT16,[1],np.array([-1000],dtype=np.float16)))
        _g.node.append(_ci)
        if len(_n.input)>2: _n.input[2]=_cn
        print("Where_4 false value -> fp16 -1000 constant", flush=True)
# Concast consistency: all Concast inputs must share one type — re-derive ACTUAL types (inits + graph inputs + Cast outs + node op types)
_real_type={}
for _i in _g.initializer: _real_type[_i.name]=_i.data_type
for _vi in _g.input: _real_type[_vi.name]=_vi.type
for _n in _g.node:
    if _n.op_type=="Cast":
        for _a in _n.attribute:
            if _a.name=="to":
                for _o in _n.output: _real_type[_o]=_a.i
    else:
        _t = TensorProto.INT64 if _n.op_type in _INT64_PRODUCERS else _fp16
        for _o in _n.output: _real_type[_o]=_t
_concat_fix=0
for _n in list(_g.node):
    if _n.op_type!="Concat" or len(_n.input)<2: continue
    _target=None
    for _i in _n.input:
        if _i=="": continue
        _t=_real_type.get(_i)
        if _t is not None: _target=_t; break
    if _target is None: _target=_fp16
    for _k,_i in enumerate(_n.input):
        if _i=="": continue
        _pt=_real_type.get(_i)
        if _pt is not None and _pt!=_target:
            _cnt[0]+=1; _co=_i+f".catf{_cnt[0]}"
            _ci=_helper.make_node("Cast",[_i],[_co],to=_target)
            _g.node.append(_ci)
            _new_in=list(_n.input); _new_in[_k]=_co
            del _n.input[:]
            for _x in _new_in: _n.input.append(_x)
            _real_type[_co]=_target
            _concat_fix+=1
print("Concat consistency casts:", _concat_fix, flush=True)

# --- 5b) save our fp16 EXTERNAL via the fresh-model approach (manual loop + fresh model, no 2GB inline proto) ---
fp16 = os.path.join(base, "decoder_fp16.onnx")
data_path16 = _os.path.join(os.path.dirname(fp16), os.path.basename(fp16)+".data")
if _os.path.exists(data_path16): _os.remove(data_path16)
_offset16=0; _offset_map16={}; _len_map16={}
_abs_data16=_os.path.abspath(data_path16)
_rel_data16=os.path.basename(fp16)+".data"
for t in m16.graph.initializer:
    if t.raw_data:
        ext = t.external_data
        while len(ext)>0: ext.pop()
        e=ext.add(); e.key="location"; e.value=_rel_data16
        e2=ext.add(); e2.key="offset"; e2.value=str(_offset16)
        e3=ext.add(); e3.key="length"; e3.value=str(len(t.raw_data))
        with open(data_path16,"ab") as fh: fh.write(t.raw_data)
        _offset_map16[t.name]=_offset16; _len_map16[t.name]=len(t.raw_data)
        _offset16 += len(t.raw_data)
        t.data_location=TensorProto.EXTERNAL
        t.raw_data=b""
_mout16 = onnx.helper.make_model(onnx.helper.make_graph(
    list(m16.graph.node), m16.graph.name, list(m16.graph.input), list(m16.graph.output),
    initializer=[], value_info=list(m16.graph.value_info), doc_string=m16.graph.doc_string))
_mout16.ir_version = m16.ir_version
_mout16.opset_import.extend(m16.opset_import)
for _t in m16.graph.initializer:
    _nt = onnx.TensorProto()
    _nt.name=_t.name; _nt.data_type=_t.data_type; _nt.dims.extend(_t.dims)
    _nt.data_location=_TP.EXTERNAL
    _ext=_nt.external_data
    while len(_ext)>0: _ext.pop()
    _e=_ext.add(); _e.key="location"; _e.value=_rel_data16
    _e2=_ext.add(); _e2.key="offset"; _e2.value=str(_offset_map16.get(_t.name,0))
    _e3=_ext.add(); _e3.key="length"; _e3.value=str(_len_map16.get(_t.name,0))
    _mout16.graph.initializer.append(_nt)
with open(fp16, "wb") as _f:
    _f.write(_mout16.SerializeToString())
print("OUR fp16 saved:", round(os.path.getsize(fp16)/1e6,1), "MB proto + .data", flush=True)
del m16; gc.collect()

# --- 6) verify our fp16 vs fp32-dq ---
import onnxruntime as ort
inp32 = np.fromfile(os.path.join(base,"first_in.bin"),dtype=np.float32).reshape(1,-1,2048)
from onnx import shape_inference
def feeds_for(f):
    si=shape_inference.infer_shapes(onnx.load(f, load_external_data=False))
    seq = inp32.shape[1]
    feeds={}
    for i in si.graph.input:
        n=i.name
        if not i.type.HasField("tensor_type"):
            continue  # non-tensor input, skip
        tt=i.type.tensor_type
        et = tt.elem_type
        dims=[d.dim_value if d.HasField("dim_value") else None for d in tt.shape.dim] if tt.HasField("shape") else []
        if n=="inputs_embeds":
            feeds[n]=inp32 if et!=onnx.TensorProto.FLOAT16 else inp32.astype(np.float16)
        elif n=="attention_mask":
            feeds[n]=np.ones((1,seq),dtype=np.int64)
        elif n=="position_ids":
            feeds[n]=np.arange(seq,dtype=np.int64).reshape(1,-1)
        elif n.startswith("past_key_values"):
            hd = dims[1] if len(dims)>1 and dims[1] else 32
            dm = dims[3] if len(dims)>3 and dims[3] else 64
            dt = np.float16 if et==onnx.TensorProto.FLOAT16 else np.float32
            feeds[n]=np.zeros((1,hd,seq,dm),dtype=dt)
        else:
            feeds[n]=inp32 if et!=onnx.TensorProto.FLOAT16 else inp32.astype(np.float16)
    return feeds
def run(f,feeds):
    s=ort.InferenceSession(f,providers=["CPUExecutionProvider"]); return s.run(None,feeds)[0].astype(np.float32)
try:
    o16=run(fp16, feeds_for(fp16)); print("OUR fp16 LOADS OK", flush=True)
    o0=run(src, feeds_for(src))
    c=np.corrcoef(o16.reshape(-1),o0.reshape(-1))[0,1]
    print("our fp16 vs fp32-dq corr=%.6f argmax(last)=%d fp32=%d"%(c,int(o16[0,-1].argmax()),int(o0[0,-1].argmax())), flush=True)
    print("OUR FP16 VALID:", c>0.98, flush=True)
except Exception as e:
    print("VERIFY FAILED:", type(e).__name__, str(e)[:200], flush=True)
