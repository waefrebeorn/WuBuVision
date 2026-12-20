#!/usr/bin/env python3
import os, sys, importlib, inspect
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
import torch
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
inner = m.model
vis = inner.vision
b0 = vis['blocks'][0]
print('vision block0 type:', type(b0).__name__)
print('vision block0 keys:', list(b0.keys()) if isinstance(b0, dict) else 'n/a')
if isinstance(b0, dict):
    for k, v in b0.items():
        print('  ', k, '->', type(v).__name__)
print('=== inner._vis_enc source ===')
if hasattr(inner, '_vis_enc'):
    print(inspect.getsource(inner._vis_enc))
print('=== inner._vis_proj source ===')
if hasattr(inner, '_vis_proj'):
    print(inspect.getsource(inner._vis_proj))
