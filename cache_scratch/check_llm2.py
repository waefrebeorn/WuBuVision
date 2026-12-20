import os,sys,torch,numpy as np
sys.path.insert(0,'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages')
os.environ['PYTHONPATH']='C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
from PIL import Image
import onnxruntime as ort
import importlib
from transformers import AutoConfig, AutoTokenizer
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
m.eval()
img = Image.open('C:/Users/eman5/wubu/loremotion/frames/cle_s01_t1_0.2.png').convert('RGB')
tok = AutoTokenizer.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
qids = tok.encode('Describe this image')
# model vision embeddings via the model's own prepare_crops path
with torch.no_grad():
    crops = m.prepare_crops(img)
    vis = m._run_vision_encoder(crops)
    vis = vis[0] if isinstance(vis,(list,tuple)) else vis
    vis = vis.float()  # (729,2048) or similar
print('model vision emb', vis.shape)
# model LLM logits with question tokens
ids = torch.tensor([qids], dtype=torch.long)
# run model's LLM: need the model's forward with vision + text; use generate-like prefill
# Use the model's _prefill with the vision embeds and text tokens to get last logits
# Simpler: get the next token via a single forward through the model's LLM
with torch.no_grad():
    # replicate: vision embeds + text embeddings -> LLM -> logits at last text position
    # use the model's internal: embed text, concat with vision, run LLM
    text_emb = m.model.text_encoder(ids) if hasattr(m.model,'text_encoder') else None
    # fallback: just run the model's generate-free forward is complex; use the exported LLM2 as reference via model LLM
    # Instead: get model next token by running model LLM directly
    # The model's LLM expects (vision_embeds, text_tokens) -> use m.model's llm
    pass
# Compare: run the EXPORTED LLM2 (Ort) with emb.bin + qids and get logits at last text position (N-1)
emb = np.fromfile('emb.bin', dtype=np.float32).reshape(1,729,2048)
sess = ort.InferenceSession('moondream2_llm2.onnx', providers=['CPUExecutionProvider'])
N = 1+729+len(qids)
logits = sess.run(None, {'input_ids': torch.tensor([qids],dtype=torch.long).numpy(), 'vision_embeds': emb})[0]  # (1, N, 51200)
last = logits[0, N-1]  # last position (vision-first-text-last)
am = int(np.argmax(last))
print('C11/LLM2 N-1 argmax token:', am, '->', repr(tok.decode([am])))
print('LLM2 logits shape', logits.shape, 'N=',N)
# also at position clen (text-first last text)
last2 = logits[0, len(qids)]
am2 = int(np.argmax(last2))
print('LLM2 clen argmax token:', am2, '->', repr(tok.decode([am2])))

# DECISIVE: run LLM2 with the MODEL's own prepare_crops vision embeddings (expected order)
with torch.no_grad():
    crops = m.prepare_crops(img)
    vis = m._run_vision_encoder(crops)
    vis = vis[0] if isinstance(vis,(list,tuple)) else vis
    vis_np = vis.float().cpu().numpy()
print('model prepare_crops vision shape', vis_np.shape)
if vis_np.shape[1]==2048 and vis_np.shape[0]==729:
    logits2 = sess.run(None, {'input_ids': torch.tensor([qids],dtype=torch.long).numpy(), 'vision_embeds': vis_np[None]})[0]
    amN = int(np.argmax(logits2[0, N-1])); amC = int(np.argmax(logits2[0, len(qids)]))
    print('LLM2(model-vis) N-1 argmax:', amN, repr(tok.decode([amN])))
    print('LLM2(model-vis) clen argmax:', amC, repr(tok.decode([amC])))
    # compare emb.bin vs model vision order
    if emb.shape==vis_np.shape:
        print('emb.bin vs model-vis cosine:', float(np.sum(emb*vis_np)/(np.linalg.norm(emb)*np.linalg.norm(vis_np))))

