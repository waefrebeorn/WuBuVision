#!/usr/bin/env python3
import os, sys, importlib
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch, torch.nn as nn
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
inner = m.model
vis = inner.vision
pe, blocks, post_ln, proj_mlp = vis['patch_emb'], vis['blocks'], vis['post_ln'], vis['proj_mlp']

# Cast vision core to float32 for Ort CPU compatibility.
pe = pe.float()
blocks = [b.float() for b in blocks]
post_ln = post_ln.float()
fc1, fc2 = proj_mlp['fc1'].float(), proj_mlp['fc2'].float()

class VisionCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_emb = pe
        self.blocks = nn.ModuleList(blocks)
        self.post_ln = post_ln
        self.fc1 = fc1
        self.fc2 = fc2
    def forward(self, patches):  # [B,729,588] float32
        x = self.patch_emb(patches)
        for b in self.blocks:
            x = b(x)
        x = self.post_ln(x)
        x = self.fc1(x)
        x = torch.nn.functional.gelu(x)
        x = self.fc2(x)
        return x

w = VisionCore().eval()
patches = torch.randn(1, 729, 588)
with torch.no_grad():
    ref = w(patches)
print('ref shape', tuple(ref.shape), 'norm', float(ref.pow(2).sum()))

path = '/c/Users/eman5/wubu/repos/WuBuVision/cache_scratch/moondream2_vision_core.onnx'
torch.onnx.export(w, (patches,), path, input_names=['patches'], output_names=['embeddings'],
                  opset_version=17, dynamo=False)
print('EXPORT DONE')

import onnxruntime as ort
s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
print('ORT in:', [(i.name, i.shape) for i in s.get_inputs()])
print('ORT out:', [(o.name, o.shape) for o in s.get_outputs()])
r = s.run(None, {'patches': patches.numpy()})
print('ORT out shape', tuple(r[0].shape), 'norm', float((r[0]**2).sum()), 'max', float(r[0].abs().max()))
print('MATCH:', torch.allclose(r[0], ref.numpy(), atol=1e-3))
