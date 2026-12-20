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
print('TEXT type', type(text).__name__, 'keys', list(text.keys())[:20])
b0 = text['blocks'][0]
print('text block0 type', type(b0).__name__, 'children', list(b0.named_children())[:20] if hasattr(b0,'named_children') else 'n/a')
print('lm_head', type(text.get('lm_head')).__name__, getattr(text.get('lm_head'),'in_features',None), getattr(text.get('lm_head'),'out_features',None))
print('post_ln', type(text.get('post_ln')).__name__, getattr(text.get('post_ln'),'normalized_shape',None))
print('has freqs_cis', 'freqs_cis' in text)
print('config.text', {k:getattr(inner.config,k,None) for k in ['text_dim','n_layers','n_heads','vocab_size','max_len'] if hasattr(inner.config,k)})
print('=== _prefill sig ===')
try: print(inspect.signature(inner._prefill))
except Exception as e: print('prefill sig err', e)
print('=== _generate_answer sig ===')
try: print(inspect.signature(inner._generate_answer))
except Exception as e: print('gen sig err', e)
print('=== forward sig ===')
try: print(inspect.signature(inner.forward))
except Exception as e: print('fwd sig err', e)
