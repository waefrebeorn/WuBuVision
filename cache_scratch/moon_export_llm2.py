#!/usr/bin/env python3
import os, sys, importlib
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch, torch.nn as nn, torch.nn.functional as F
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
# token embedding: nn.Embedding if present, else tied to lm_head.weight.t()
emb = None
for modname, mod in inner.named_modules():
    if isinstance(mod, torch.nn.Embedding):
        emb = mod; print('emb Embedding', modname, flush=True); break
if emb is None:
    print('no nn.Embedding -> tied to lm_head', flush=True)
bos_id = int(getattr(inner.config.tokenizer, 'bos_id', 0))
print('bos_id', bos_id, flush=True)
for b in text['blocks']:
    b.kv_cache = None

T = 4
V = 729
class EmbWrap(nn.Module):
    def __init__(self, emb, lm_head):
        super().__init__(); self.emb=emb; self.lm_head=lm_head
    def forward(self, ids):
        if self.emb is not None:
            return self.emb(ids)
        return F.embedding(ids, self.lm_head.weight)  # tied: embed table == lm_head.weight [51200,2048]
class LLMWrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.embw = EmbWrap(emb, lm_head)
        self.text_decoder = text_decoder
        self.text = text
        self.post_ln = post_ln
        self.lm_head = lm_head
        self.tcfg = tcfg
        self.bos_id = bos_id
    def forward(self, input_ids, vision_embeds):
        tok = self.embw(input_ids)
        bos = self.embw(torch.full((1,1), self.bos_id, dtype=torch.long, device=input_ids.device))
        x = torch.cat([bos, vision_embeds, tok], dim=1)
        N = x.shape[1]
        mask = torch.tril(torch.ones(N, N, device=x.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        pos = torch.arange(N, device=x.device)
        h = self.text_decoder(x, self.text, mask, pos, self.tcfg, None)
        h = self.post_ln(h)
        logits = self.lm_head(h)
        return logits

w = LLMWrap().eval()
ids = torch.randint(0, 1000, (1, T))
vis = torch.randn(1, V, 2048)
with torch.no_grad():
    ref = w(ids, vis)
print('LLM2 ref', tuple(ref.shape), 'norm', float(ref.pow(2).sum()), flush=True)

path = 'moondream2_llm2.onnx'
torch.onnx.export(w, (ids, vis), path, input_names=['input_ids','vision_embeds'],
                  output_names=['logits'], opset_version=18, dynamo=True,
                  dynamic_axes={'input_ids': {1: 'T'}, 'logits': {1: 'N'}})
print('EXPORT DONE', flush=True)
import numpy as np, onnxruntime as ort
s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
print('ORT in:', [(i.name, i.shape) for i in s.get_inputs()], flush=True)
r = s.run(None, {'input_ids': ids.numpy(), 'vision_embeds': vis.numpy()})[0]
print('ORT shape', r.shape, 'norm', float((r.astype(np.float64)**2).sum()), flush=True)
print('MATCH:', np.allclose(r, ref.detach().numpy(), atol=1e-2), flush=True)
