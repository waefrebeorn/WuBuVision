#!/usr/bin/env python3
"""Export fp32 moondream2 text decoder with the SAME interface as decoder_int8.onnx:
   inputs_embeds [1,T,2048] -> logits [1,T,51200]  (prefill-only, no KV).
This lets us greedy-compare fp32 vs int8 on identical inputs to settle
int8-quality vs emb.bin vs prompt for the 1-token EOS / degeneracy."""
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
inner = m.model.float()
G = inner._prefill.__globals__
text_decoder = G['text_decoder']
text = inner.text
post_ln = text['post_ln'].float()
lm_head = text['lm_head'].float()
tcfg = inner.config.text
emb = None
for modname, mod in inner.named_modules():
    if isinstance(mod, torch.nn.Embedding):
        emb = mod; break
if emb is None:
    emb = nn.Embedding(lm_head.weight.shape[0], lm_head.weight.shape[1])
    emb.weight = lm_head.weight  # tied
bos_id = int(getattr(inner.config.tokenizer, 'bos_id', 0))
for b in text['blocks']:
    b.kv_cache = None

class EmbInputsWrap(nn.Module):
    """inputs_embeds [1,T,D] -> logits [1,T,V]. Prefill-only (no KV)."""
    def __init__(self):
        super().__init__()
        self.text_decoder = text_decoder
        self.text = text
        self.post_ln = post_ln
        self.lm_head = lm_head
        self.tcfg = tcfg
    def forward(self, inputs_embeds):
        N = inputs_embeds.shape[1]
        mask = torch.tril(torch.ones(N, N, device=inputs_embeds.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        pos = torch.arange(N, device=inputs_embeds.device)
        h = self.text_decoder(inputs_embeds, self.text, mask, pos, self.tcfg, None)
        h = self.post_ln(h)
        logits = self.lm_head(h)
        return logits

wrap = EmbInputsWrap().eval()
torch.onnx.export(
    wrap, (torch.randn(1, 8, 2048),),
    'llm2_fp32_embeds.onnx',
    input_names=['inputs_embeds'], output_names=['logits'],
    dynamic_axes={'inputs_embeds': {1: 'T'}, 'logits': {1: 'T'}},
    opset_version=17,
    do_constant_folding=True,
)
print('exported llm2_fp32_embeds.onnx', flush=True)