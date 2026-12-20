#!/usr/bin/env python3
# Export Moondream2 vision encoder to ONNX via a thin nn.Module wrapper.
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
print('VISION keys:', list(vis.keys()))

img = torch.randn(1, 3, 378, 378)
try:
    with torch.no_grad():
        out = vis(img)
    print('VISION(image) OK ->', tuple(out.shape))
except Exception as e:
    print('VISION(image) FAILED:', repr(e))

class Wrap(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v
    def forward(self, x):
        return self.v(x)

w = Wrap(vis).eval()
with torch.no_grad():
    ref = w(img)
print('ref shape', tuple(ref.shape))

os.makedirs('/c/Users/eman5/wubu/repos/WuBuVision/cache_scratch', exist_ok=True)
path = '/c/Users/eman5/wubu/repos/WuBuVision/cache_scratch/moondream2_vision.onnx'
torch.onnx.export(w, (img,), path, input_names=['image'], output_names=['embeddings'], opset_version=17, dynamo=False)
print('EXPORT DONE')

import onnxruntime as ort
s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
print('ORT inputs:', [(i.name, i.shape) for i in s.get_inputs()])
print('ORT outputs:', [(o.name, o.shape) for o in s.get_outputs()])
r = s.run(None, {'image': img.numpy()})
print('ORT out shape:', tuple(r[0].shape), 'norm:', float((r[0]**2).sum()), 'max:', float(r[0].abs().max()))
# compare to torch ref
print('MATCH:', torch.allclose(r[0], ref.numpy(), atol=1e-3))
