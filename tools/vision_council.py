
#!/usr/bin/env python3
"""Council of vision (CPU, no Ollama). Same frame -> independent models -> aggregated opinion.
Members:
  yunet   (ONNX/CPU) face-detection -> boxes + score
  sface   (ONNX/CPU) face-recognition -> 128-d embeddings + cosine similarity
  moondream2 (HF transformers, CPU) free-text description  [transformers<5 required]
Usage: python vision_council.py <image> [--json] [--no-vlm] [--vlm moondream2]
"""
import sys, os, json, argparse
import numpy as np

YUNET = r"C:/Users/eman5/wubu/tools/models/yunet.onnx"
SFACE = r"C:/Users/eman5/wubu/tools/models/sface.onnx"

def _yunet_raw(img, score_thr=0.6):
    import cv2
    h, w = img.shape[:2]
    det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), score_thr, 0.3, 5000)
    n, faces = det.detect(img)
    return [] if faces is None else [np.asarray(f, dtype=np.float32) for f in faces]

def _yunet(img, score_thr=0.6):
    return [{"box": [int(f[0]), int(f[1]), int(f[2]), int(f[3])], "score": round(float(f[-1]), 3)}
            for f in _yunet_raw(img, score_thr)]

def _sface_feats(img, raw):
    import cv2
    if not os.path.exists(SFACE): return []
    try: rec = cv2.FaceRecognizerSF_create(SFACE, "")
    except Exception: return []
    out = []
    for f in raw:
        try: out.append(np.asarray(rec.feature(rec.alignCrop(img, f))).flatten())
        except Exception: out.append(None)
    return out

def _cos(a, b):
    if a is None or b is None: return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a,b)/(na*nb)) if na and nb else 0.0

def yunet_member(img_path, thr=0.6):
    import cv2
    img = cv2.imread(img_path)
    if img is None: return {"model":"yunet","status":"cannot-read"}
    raw = _yunet_raw(img, thr); faces = _yunet(img, thr); feats = _sface_feats(img, raw)
    return {"model":"yunet","task":"face-detection","count":len(faces),"faces":faces,
            "embedding_dim": int(feats[0].shape[0]) if feats and feats[0] is not None else 0}

def sface_member(img_path, thr=0.6):
    import cv2
    img = cv2.imread(img_path)
    if img is None: return {"model":"sface","status":"cannot-read"}
    if not os.path.exists(SFACE): return {"model":"sface","status":"no-model"}
    raw = _yunet_raw(img, thr); faces = _yunet(img, thr); feats = _sface_feats(img, raw)
    sims = [[round(_cos(feats[i],feats[j]),3) for j in range(len(feats))] for i in range(len(feats))]
    return {"model":"sface","task":"face-recognition","count":len(faces),
            "embedding_dim": int(feats[0].shape[0]) if feats and feats[0] is not None else 0,
            "similarity_matrix": sims}

_MOOD = None
def moondream2_member(img_path, model_id="vikhyatk/moondream2", revision="2025-06-21", prompt="Describe this image in detail: people, actions, setting, any text, mood."):
    global _MOOD
    try:
        import torch
        from transformers import AutoModelForCausalLM
        from PIL import Image
        if _MOOD is None:
            print("[moondream2] loading on CPU (weights cached)...", flush=True)
            _MOOD = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, trust_remote_code=True, torch_dtype=torch.float32)
            _MOOD.eval()
        img = Image.open(img_path).convert("RGB")
        out = _MOOD.query(img, prompt)
        return {"model":"moondream2","task":"describe","opinion": out.get("answer", str(out)) if isinstance(out,dict) else str(out)}
    except Exception as e:
        return {"model":"moondream2","status":f"failed: {e}"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-vlm", action="store_true")
    a = ap.parse_args()
    council = {"image": os.path.basename(a.image), "opinions": []}
    council["opinions"].append(yunet_member(a.image))
    council["opinions"].append(sface_member(a.image))
    if not a.no_vlm:
        council["opinions"].append(moondream2_member(a.image))
    faces = [o for o in council["opinions"] if o.get("task")=="face-detection"]
    council["aggregate"] = {"face_count": faces[0]["count"] if faces else 0,
        "models_live": [o["model"] for o in council["opinions"] if "status" not in o],
        "n_opinions": len(council["opinions"])}
    if a.json: print(json.dumps(council, indent=2))
    else:
        print(f"=== COUNCIL: {council['image']} ===")
        for o in council["opinions"]:
            if "opinion" in o: print(f"[{o['model']}] {o['opinion'][:600]}")
            elif o.get("task")=="face-recognition": print(f"[{o['model']}] {o.get('count',0)} face(s) dim={o.get('embedding_dim','-')} sim={o.get('similarity_matrix')}")
            elif o.get("faces"): print(f"[{o['model']}] {o['count']} face(s): {o['faces'][:4]}")
            else: print(f"[{o.get('model')}] {o.get('status')}")
        print(f"--- aggregate: {council['aggregate']['face_count']} face(s), models: {council['aggregate']['models_live']} ---")

if __name__ == "__main__":
    main()
