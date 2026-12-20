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
# find the vision_encoder helper in the module
print('module attrs with vision:', [a for a in dir(hm) if 'vision' in a.lower() or 'crop' in a.lower()])
# The helpers are imported into the model's namespace; find them
ns = getattr(inner, '__globals__', None)
# Try to get vision_encoder from the moondream2 code module
import importlib as il
# locate the module that defines vision_encoder
for modname in ['hf_moondream','vision','image_crops','utils']:
    try:
        mod = il.import_module('transformers_modules.vikhyatk.moondream2.' + list(il.import_module('transformers_modules.vikhyatk.moondream2').__dict__.keys())[0] + '.' + modname) if False else None
    except Exception:
        pass
print('inner._vis_enc globals keys:', [k for k in (inner._vis_enc.__globals__ if hasattr(inner,'_vis_enc') else {}) if 'vision' in k.lower() or 'crop' in k.lower()][:20])
