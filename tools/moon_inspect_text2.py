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
text = inner.text
print('lm_head', type(text['lm_head']).__name__, text['lm_head'].in_features, text['lm_head'].out_features)
print('post_ln shape', text['post_ln'].normalized_shape)
print('n blocks', len(text['blocks']))
print('config text dims:', {k:getattr(inner.config,k,None) for k in ['text_dim','n_layer','n_head','vocab_size','max_length','seq_length'] if hasattr(inner.config,k)})
print('=== _prefill sig ===')
try: print(inspect.signature(inner._prefill))
except Exception as e: print('err', e)
print('=== _generate_answer sig ===')
try: print(inspect.signature(inner._generate_answer))
except Exception as e: print('err', e)
print('=== model.forward sig ===')
try: print(inspect.signature(inner.forward))
except Exception as e: print('err', e)
print('=== query sig ===')
try: print(inspect.signature(m.query))
except Exception as e: print('err', e)
# Does text block use rope? check for a rope helper in globals
G = inner._prefill.__globals__ if hasattr(inner,'_prefill') else {}
print('prefill globals rope-ish:', [k for k in G if 'rope' in k.lower() or 'freqs' in k.lower()][:10])
