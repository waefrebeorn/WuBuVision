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
print('=== encode_image source ===')
print(inspect.getsource(m.encode_image))
print('=== vision children ===')
for k, v in vis.items():
    print(k, '->', type(v).__name__)
print('=== model methods with vision ===')
for name, val in vars(inner).items():
    if callable(val) and 'vision' in name.lower():
        print('INNER METHOD', name)
print('=== HfMoondream public methods ===')
print([a for a in dir(m) if not a.startswith('_')])
