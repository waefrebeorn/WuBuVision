#!/usr/bin/env python3
import os, sys, importlib, math
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
inner = m.model
vis = inner.vision
vc = inner.config.vision
print('vision config:', {k: getattr(vc, k, None) for k in ['enc_dim','enc_n_layers','enc_n_head','enc_head_dim','patch_size','image_size'] if hasattr(vc,k)})
D = vc.enc_dim
H = vc.enc_n_heads

class Block(nn.Module):
    def __init__(self, bd):
        super().__init__()
        self.ln1 = bd['ln1'].float()
        self.qkv = bd['attn']['qkv'].float()
        self.proj = bd['attn']['proj'].float()
        self.ln2 = bd['ln2'].float()
        self.fc1 = bd['mlp']['fc1'].float()
        self.fc2 = bd['mlp']['fc2'].float()
    def forward(self, x):
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(x.shape[0], x.shape[1], 3, H, D//H).permute(2,0,3,1,4)
        q,k,v = qkv[0],qkv[1],qkv[2]
        attn = F.scaled_dot_product_attention(q,k,v)
        attn = attn.transpose(1,2).reshape(x.shape[0], x.shape[1], D)
        x = x + self.proj(attn)
        h = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h)))
        return x

print('proj_mlp fc1 in/out:', vis['proj_mlp']['fc1'].in_features, vis['proj_mlp']['fc1'].out_features)
print('proj_mlp fc2 in/out:', vis['proj_mlp']['fc2'].in_features, vis['proj_mlp']['fc2'].out_features)
print('post_ln shape:', vis['post_ln'].normalized_shape)
print('patch_emb out:', vis['patch_emb'].out_features)

class VisionCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_emb = vis['patch_emb'].float()
        self.blocks = nn.ModuleList([Block(b) for b in vis['blocks']])
        self.post_ln = vis['post_ln'].float()
        self.fc1 = vis['proj_mlp']['fc1'].float()
        self.fc2 = vis['proj_mlp']['fc2'].float()
    def forward(self, patches):  # [B,729,588]
        x = self.patch_emb(patches)
        for b in self.blocks:
            x = b(x)
        x = self.post_ln(x)
        x = self.fc2(F.gelu(self.fc1(x)))
        return x

w = VisionCore().eval()
patches = torch.randn(1, 729, 588)
with torch.no_grad():
    ref = w(patches)
print('CORE ref', tuple(ref.shape), 'norm', float(ref.pow(2).sum()), flush=True)

path = '/c/Users/eman5/wubu/repos/WuBuVision/cache_scratch/moondream2_vision_core.onnx'
torch.onnx.export(w, (patches,), path, input_names=['patches'], output_names=['embeddings'], opset_version=17, dynamo=True)
print('EXPORT DONE', flush=True)
import onnxruntime as ort
s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
print('ORT in:', [(i.name, i.shape) for i in s.get_inputs()], flush=True)
print('ORT out:', [(o.name, o.shape) for o in s.get_outputs()], flush=True)
r = s.run(None, {'patches': patches.numpy()})
print('ORT shape', tuple(r[0].shape), 'norm', float((r[0]**2).sum()), 'max', float(r[0].abs().max()), flush=True)
print('MATCH:', torch.allclose(r[0], ref.numpy(), atol=1e-3), flush=True)
