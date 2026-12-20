#!/usr/bin/env python3
import os, sys, importlib
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch, torch.nn as nn
from transformers import AutoConfig
from PIL import Image
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
inner = m.model
inner = inner.float()  # float32 for Ort CPU compatibility
G = inner._run_vision_encoder.__globals__
prepare_crops = G['prepare_crops']
reconstruct_from_crops = G['reconstruct_from_crops']

# Single small source -> hopefully 1 crop
img = Image.frombytes('RGB', (64, 64), os.urandom(64*64*3))
all_crops, tiling = prepare_crops(img, inner.config.vision, device=inner.device)
all_crops = all_crops.float()  # match float32 weights
print('all_crops', tuple(all_crops.shape), flush=True)

class Wrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = inner
    def forward(self, crops):
        outputs = self.inner._vis_enc(crops)
        g = outputs[0]
        local = outputs[1:]
        v = self.inner.config.vision
        local_f = local.reshape(-1, v.enc_n_layers, v.enc_n_layers, v.enc_dim)
        recon = reconstruct_from_crops(local_f, tiling, patch_size=1, overlap_margin=v.overlap_margin)
        return self.inner._vis_proj(g, recon)

w = Wrap().eval()
with torch.no_grad():
    out = w(all_crops)
print('EXPORT out', tuple(out.shape), 'norm', float(out.pow(2).sum()), flush=True)

path = 'moondream2_vision.onnx'
torch.onnx.export(w, (all_crops,), path, input_names=['crops'], output_names=['embeddings'], opset_version=18, dynamo=True)
print('EXPORT DONE', flush=True)
import onnxruntime as ort
s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
print('ORT in:', [(i.name, i.shape) for i in s.get_inputs()], flush=True)
print('ORT out:', [(o.name, o.shape) for o in s.get_outputs()], flush=True)
r = s.run(None, {'crops': all_crops.numpy()})
print('ORT shape', tuple(r[0].shape), 'norm', float((r[0]**2).sum()), flush=True)
print('MATCH:', torch.allclose(r[0], out.numpy(), atol=1e-3), flush=True)
