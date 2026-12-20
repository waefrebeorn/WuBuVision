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
inner = inner.float()
G = inner._run_vision_encoder.__globals__
vis = inner.vision
vc = inner.config.vision
reconstruct_from_crops = G['reconstruct_from_crops']
patch_size = 14; overlap_margin = vc.overlap_margin; max_crops = vc.max_crops
base = 378; enc_dim = vc.enc_dim

def select_tiling(height, width, crop_size, max_crops):
    if height <= crop_size or width <= crop_size: return (1,1)
    min_h = math.ceil(height/crop_size); min_w = math.ceil(width/crop_size)
    if min_h*min_w > max_crops:
        ratio = math.sqrt(max_crops/(min_h*min_w))
        return (max(1, math.floor(min_h*ratio)), max(1, math.floor(min_w*ratio)))
    h_tiles = math.floor(math.sqrt(max_crops*height/width))
    w_tiles = math.floor(math.sqrt(max_crops*width/height))
    h_tiles = max(h_tiles, min_h); w_tiles = max(w_tiles, min_w)
    if h_tiles*w_tiles > max_crops:
        if w_tiles > h_tiles: w_tiles = math.floor(max_crops/h_tiles)
        else: h_tiles = math.floor(max_crops/w_tiles)
    return (max(1,h_tiles), max(1,w_tiles))

IH, IW = 480, 864
margin_px = patch_size*overlap_margin; total_margin = margin_px*2
crop_window = (base//patch_size - 2*overlap_margin)*patch_size
th, tw = select_tiling(IH-total_margin, IW-total_margin, crop_window, max_crops)
target_h = th*crop_window + total_margin; target_w = tw*crop_window + total_margin
print('tiling', (th,tw), 'target', (target_h,target_w), flush=True)

class VWrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = inner
        self.recon = reconstruct_from_crops
        self.th=th; self.tw=tw; self.target_h=target_h; self.target_w=target_w
        self.base=base; self.overlap_margin=overlap_margin; self.patch_size=patch_size; self.enc_dim=enc_dim
    def forward(self, img):  # (1,3,IH,IW) float 0-255 CHW
        resized = F.interpolate(img, size=(self.target_h, self.target_w), mode='bilinear', align_corners=False)
        global_c = F.interpolate(img, size=(self.base,self.base), mode='bilinear', align_corners=False)
        crops = [global_c]
        for i in range(self.th):
            for j in range(self.tw):
                y0=i*crop_window; x0=j*crop_window
                w = resized[:,:, y0:y0+self.base, x0:x0+self.base]
                if w.shape[-1] < self.base or w.shape[-2] < self.base:
                    w = F.interpolate(w, size=(self.base,self.base), mode='bilinear', align_corners=False)
                crops.append(w)
        all_crops = torch.cat(crops, dim=0).div(255.0).sub(0.5).div(0.5)
        outputs = self.inner._vis_enc(all_crops)
        g = outputs[0]; local = outputs[1:]
        local_f = local.reshape(-1, vc.enc_n_layers, vc.enc_n_layers, self.enc_dim)
        recon = self.recon(local_f, (self.th, self.tw), 1, self.overlap_margin)
        return self.inner._vis_proj(g, recon)

w = VWrap().eval()
img = torch.rand(1,3,IH,IW)*255
with torch.no_grad():
    ref = w(img)
print('ref', tuple(ref.shape), 'norm', float(ref.pow(2).sum()), flush=True)
path = 'moondream2_vision_full.onnx'   # relative -> no backslash temp-dir bug
torch.onnx.export(w, (img,), path, input_names=['img'], output_names=['embeddings'], opset_version=18, dynamo=True)
print('EXPORT DONE', flush=True)
import numpy as np, onnxruntime as ort
s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
r = s.run(None, {'img': img.numpy()})[0]
print('ORT shape', r.shape, 'norm', float((r.astype(np.float64)**2).sum()))
print('MATCH:', np.allclose(r, ref.detach().numpy(), atol=1e-2), flush=True)
