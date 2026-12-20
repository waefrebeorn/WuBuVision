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
print('=== _run_vision_encoder source ===')
print(inspect.getsource(m._run_vision_encoder))
print('=== proj_mlp type ===')
print(type(m.model.vision['proj_mlp']).__name__, list(m.model.vision['proj_mlp'].keys()))
print('=== blocks[0] type ===')
print(type(m.model.vision['blocks'][0]).__name__)
print('=== config vision dims ===')
c = m.config
print({k: getattr(c, k, None) for k in ['image_size','patch_size','hidden_size','num_layers','num_attention_heads','intermediate_size'] if hasattr(c,k)})
