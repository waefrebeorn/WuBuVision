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
inner = inner.float()
G = inner._prefill.__globals__
text_decoder = G['text_decoder']
text = inner.text
post_ln = text['post_ln'].float()
lm_head = text['lm_head'].float()
tcfg = inner.config.text
N = 734  # 1 BOS + 729 vision + 4 text tokens (fixed for first export)

class LLMWrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_decoder = text_decoder
        self.text = text
        self.post_ln = post_ln
        self.lm_head = lm_head
        self.tcfg = tcfg
    def forward(self, x_embeds, attn_mask, pos_ids):
        h = self.text_decoder(x_embeds, self.text, attn_mask, pos_ids, self.tcfg, None)
        h = self.post_ln(h)
        logits = self.lm_head(h)
        return logits

w = LLMWrap().eval()
# Set kv_cache=None on each block -> attention falls back to full recompute attention (the
# text_decoder attention helper skips cache update when kv_cache is None).
for b in text['blocks']:
    b.kv_cache = None
x = torch.randn(1, N, 2048)
mask = torch.tril(torch.ones(N, N)).bool().unsqueeze(0).unsqueeze(0)  # causal
pos = torch.arange(N)
with torch.no_grad():
    ref = w(x, mask, pos)
print('LLM ref', tuple(ref.shape), 'norm', float(ref.pow(2).sum()), flush=True)

path = 'moondream2_llm.onnx'
torch.onnx.export(w, (x, mask, pos), path, input_names=['x_embeds','attn_mask','pos_ids'],
                  output_names=['logits'], opset_version=18, dynamo=True)
print('EXPORT DONE', flush=True)
import onnxruntime as ort
s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
print('ORT in:', [(i.name, i.shape) for i in s.get_inputs()], flush=True)
print('ORT out:', [(o.name, o.shape) for o in s.get_outputs()], flush=True)
r = s.run(None, {'x_embeds': x.numpy(), 'attn_mask': mask.numpy(), 'pos_ids': pos.numpy()})
print('ORT shape', tuple(r[0].shape), 'norm', float((r[0]**2).sum()), 'max', float(r[0].abs().max()), flush=True)
print('MATCH:', torch.allclose(r[0], ref.numpy(), atol=1e-2), flush=True)
