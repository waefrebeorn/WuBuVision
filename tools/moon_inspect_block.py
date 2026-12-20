#!/usr/bin/env python3
import os, sys, importlib
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
inner = m.model
vis = inner.vision
b0 = vis['blocks'][0]
print('block0 type:', type(b0).__name__)
print('block0 children:', list(b0.named_children()))
# Try calling the block as a module on a test tensor
x = torch.randn(1, 729, 1152)
try:
    with torch.no_grad():
        y = b0(x)
    print('block0(x) OK ->', tuple(y.shape))
except Exception as e:
    print('block0(x) FAILED:', repr(e))
