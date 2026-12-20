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
sess = ort.InferenceSession('moondream2_llm2.onnx', providers=['CPUExecutionProvider'])
N = 1+729+len(qids)
# get model vision embeddings via the model's internal vision pipeline
# HfMoondream delegates to m.model; try prepare_crops / _run_vision_encoder on the inner model
inner = getattr(m, 'model', m)
vis_np = None
for name in ['_run_vision_encoder','prepare_crops','_encode_image']:
    fn = getattr(inner, name, None) or getattr(m, name, None)
    if fn is None: continue
    try:
        with torch.no_grad():
            if name=='prepare_crops':
                crops = fn(img); v = inner._run_vision_encoder(crops); v = v[0] if isinstance(v,(list,tuple)) else v
            else:
                v = fn(img)
            vis_np = v.float().detach().cpu().numpy()
            if vis_np.ndim==3: vis_np=vis_np[0]
            print('got via', name, vis_np.shape); break
    except Exception as e:
        print('via', name, 'failed:', e)
if vis_np is None or vis_np.shape[1]!=2048 or vis_np.shape[0]!=729:
    print('could not get 729x2048 model vision; shape', None if vis_np is None else vis_np.shape)
else:
    logits2 = sess.run(None, {'input_ids': torch.tensor([qids],dtype=torch.long).numpy(), 'vision_embeds': vis_np[None]})[0]
    amN = int(np.argmax(logits2[0, N-1])); amC = int(np.argmax(logits2[0, len(qids)]))
    print('LLM2(model-vis) N-1 argmax:', amN, repr(tok.decode([amN])))
    print('LLM2(model-vis) clen argmax:', amC, repr(tok.decode([amC])))
    emb = np.fromfile('emb.bin', dtype=np.float32).reshape(1,729,2048)
    print('emb.bin vs model-vis cosine:', float(np.sum(emb*vis_np)/(np.linalg.norm(emb)*np.linalg.norm(vis_np))))
