#!/usr/bin/env python3
import os, sys, importlib
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
hm = importlib.import_module(type(cfg).__module__)
m = hm.HfMoondream.from_pretrained('vikhyatk/moondream2', trust_remote_code=True)
m.eval()
img_path = sys.argv[1] if len(sys.argv) > 1 else '../../loremotion/frames/cle_s01_t1_0.2.png'
question = sys.argv[2] if len(sys.argv) > 2 else 'Describe this image'
from PIL import Image
img = Image.open(img_path).convert('RGB')
with torch.no_grad():
    ans = m.query(img, question)
print('REFERENCE_ANSWER:', ans)
