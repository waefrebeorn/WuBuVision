#!/usr/bin/env python3
import os, sys, numpy as np
RP = 'C:/Users/eman5/AppData/Roaming/Python/Python314/site-packages'
sys.path.insert(0, RP)
os.environ['PYTHONPATH'] = RP
import onnxruntime as ort
import numpy as np
from PIL import Image

# build the SAME input the C11 uses: (1,3,480,864) 0-255 CHW
img = Image.open('C:/Users/eman5/wubu/loremotion/frames/cle_s01_t1_0.2.png').convert('RGB')
W,H = img.size
arr = np.array(img)  # HxWx3
# C11 builds (1,3,H,W) CHW 0-255
inp = np.transpose(arr, (2,0,1))[None].astype(np.float32)  # 1,3,H,W
print("input shape", inp.shape, "expected (1,3,480,864)")
print("PIL px R00=%f G00=%f B00=%f R01=%f G01=%f B01=%f" % (inp[0,0,0,0],inp[0,1,0,0],inp[0,2,0,0],inp[0,0,0,1],inp[0,1,0,1],inp[0,2,0,1]))
print("PIL MID y=240 x=400 R=%f G=%f B=%f | R2=%f G2=%f B2=%f" % (inp[0,0,240,400],inp[0,1,240,400],inp[0,2,240,400],inp[0,0,241,400],inp[0,1,241,400],inp[0,2,241,400]))
print("PIL input norm=%.4f sum=%.2f" % (float(np.sqrt((inp.astype(np.float64)**2).sum())), float(inp.astype(np.float64).sum())))

sess = ort.InferenceSession('C:/Users/eman5/wubu/repos/WuBuVision/cache_scratch/moondream2_vision_full.onnx', providers=['CPUExecutionProvider'])
out = sess.run(None, {'img': inp})[0]
print("ONNX output", out.shape, "norm", float(np.sqrt((out**2).sum())))

# compare to C11 emb.bin
emb = np.fromfile('/c/Users/eman5/wubu/repos/WuBuVision/cache_scratch/emb.bin', dtype=np.float32)
print("emb.bin", emb.shape, "norm", float(np.sqrt((emb**2).sum())))
if emb.shape == out.reshape(-1).shape:
    diff = np.abs(emb - out.reshape(-1))
    print("max abs diff C11-emb vs ONNX-PIL:", float(diff.max()))
    print("cosine:", float(np.dot(emb, out.reshape(-1)) / (np.linalg.norm(emb)*np.linalg.norm(out.reshape(-1)))))
else:
    print("SHAPE MISMATCH")
