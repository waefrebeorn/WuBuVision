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
print('m type', type(m).__name__, 'inner type', type(inner).__name__)
print('m has _run_vision_encoder:', hasattr(m, '_run_vision_encoder'))
print('inner has _run_vision_encoder:', hasattr(inner, '_run_vision_encoder'))
if hasattr(inner, '_run_vision_encoder'):
    print(inspect.getsource(inner._run_vision_encoder))
# Also check whether m is the inner (has .vision directly)
print('m has .vision:', hasattr(m, 'vision'))
print('inner has .vision:', hasattr(inner, 'vision'))
