#!/usr/bin/env python3
import os, sys, numpy as np
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import torch, onnxruntime as ort
from PIL import Image
import importlib
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
m.eval()
img = Image.open('C:/Users/eman5/wubu/loremotion/frames/cle_s01_t1_0.2.png').convert('RGB')

# ground-truth model vision embeddings (full prepare_crops path)
with torch.no_grad():
    # replicate the model's vision: prepare_crops then _vis_enc + reconstruct + _vis_proj
    crops = m.prepare_crops(img) if hasattr(m,'prepare_crops') else None
    # fall back: run the model's actual vision via a tiny forward on the image tokens
    # simpler: use the model's own encoding through the ONNX-equivalent path
    # We'll compute via the model's _run_vision_encoder equivalent using its crops
    if crops is not None:
        vis = m._run_vision_encoder(crops) if hasattr(m,'_run_vision_encoder') else None
        if vis is not None:
            emb_model = vis[0] if isinstance(vis,(list,tuple)) else vis
            print("model vision emb", tuple(emb_model.shape) if torch.is_tensor(emb_model) else type(emb_model))
            np.save('C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch/model_emb.npy', emb_model.detach().cpu().numpy())
            print("saved model_emb.npy", emb_model.shape)

# full ONNX on 0-255 PIL
arr = np.array(img)
inp255 = np.transpose(arr,(2,0,1))[None].astype(np.float32)
inp01 = inp255/255.0
sess = ort.InferenceSession('C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch/moondream2_vision_full.onnx', providers=['CPUExecutionProvider'])
o255 = sess.run(None,{'img':inp255})[0]
o01 = sess.run(None,{'img':inp01})[0]
print("onnx 0-255 norm", float(np.sqrt((o255**2).sum())))
print("onnx 0-1   norm", float(np.sqrt((o01**2).sum())))
if os.path.exists('/c/Users/eman5/wubu/repos/WuBuVision/cache_scratch/model_emb.npy'):
    me = np.load('C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch/model_emb.npy')
    if me.shape==o255.shape:
        print("model vs onnx0255 cosine", float(np.sum(me*o255)/(np.linalg.norm(me)*np.linalg.norm(o255))))
        print("model vs onnx01   cosine", float(np.sum(me*o01)/(np.linalg.norm(me)*np.linalg.norm(o01))))
