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
vis = inner.vision  # ModuleDict: patch_emb(Linear), blocks(ModuleList), post_ln(LayerNorm), proj_mlp(ModuleDict)
print('proj_mlp keys:', list(vis['proj_mlp'].keys()))
pe, blocks, post_ln, proj_mlp = vis['patch_emb'], vis['blocks'], vis['post_ln'], vis['proj_mlp']
print('patch_emb in/out:', pe.in_features, pe.out_features)
print('n blocks:', len(blocks))
print('proj_mlp sub:', {k: type(v).__name__ for k, v in proj_mlp.items()})

# Try to replicate the vision forward on patches [1,729,588]
patches = torch.randn(1, 729, 588)
def vision_fwd(x):
    x = pe(x)
    for b in blocks:
        x = b(x)
    x = post_ln(x)
    # proj_mlp is a ModuleDict; try its forward / first submodule
    try:
        x = proj_mlp(x)
    except Exception:
        x = proj_mlp[list(proj_mlp.keys())[0]](x)
    return x

try:
    with torch.no_grad():
        out = vision_fwd(patches)
    print('MANUAL vision OK ->', tuple(out.shape))
except Exception as e:
    print('MANUAL FAILED:', repr(e))
