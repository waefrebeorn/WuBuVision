
#!/usr/bin/env python3
"""Council of vision: same frame -> multiple independent models -> aggregated opinion.
Members (both ONNX/CPU, offline, fast):
  yunet  face-detection   -> boxes + confidence
  sface  face-recognition -> 128-d embeddings + cosine identity similarity
A future VLM member (moondream via Ollama) appends a free-text description.
Usage: python vision_council.py <image> [--json] [--no-vlm]
"""
import sys, os, json, argparse, urllib.request
import numpy as np

YUNET = r"C:/Users/eman5/wubu/tools/models/yunet.onnx"
SFACE = r"C:/Users/eman5/wubu/tools/models/sface.onnx"
OLLAMA = "http://localhost:11434"

def _yunet_raw(img, score_thr=0.6):
    """Return raw YUNet face rows (15 values: x,y,w,h,5 landmarks,2 right/left eye,score)."""
    import cv2
    h, w = img.shape[:2]
    det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), score_thr, 0.3, 5000)
    n, faces = det.detect(img)
    if faces is None: return []
    return [np.asarray(f, dtype=np.float32) for f in faces]

def _yunet(img, score_thr=0.6):
    return [{"box": [int(f[0]), int(f[1]), int(f[2]), int(f[3])],
             "score": round(float(f[-1]), 3)} for f in _yunet_raw(img, score_thr)]

def _sface_feats(img, faces):
    """128-d embedding per face via SFace alignCrop+feature."""
    import cv2
    if not os.path.exists(SFACE):
        return []
    try:
        rec = cv2.FaceRecognizerSF_create(SFACE, "")
    except Exception:
        return []
    feats = []
    for f in faces:
        try:
            aligned = rec.alignCrop(img, np.array(f, dtype=np.float32))
            feat = rec.feature(aligned)
            feats.append(np.asarray(feat).flatten())
        except Exception:
            feats.append(None)
    return feats

def _cos(a, b):
    if a is None or b is None: return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0

def yunet_member(img_path, score_thr=0.6):
    import cv2
    img = cv2.imread(img_path)
    if img is None: return {"model": "yunet", "status": "cannot-read"}
    raw = _yunet_raw(img, score_thr)
    faces = _yunet(img, score_thr)
    feats = _sface_feats(img, raw)
    return {"model": "yunet", "task": "face-detection", "count": len(faces),
            "faces": faces, "embedding_dim": int(feats[0].shape[0]) if feats and feats[0] is not None else 0,
            "embeddings": [None if f is None else [round(float(x),4) for x in f] for f in feats]}

def sface_member(img_path, score_thr=0.6):
    import cv2
    img = cv2.imread(img_path)
    if img is None: return {"model": "sface", "status": "cannot-read"}
    if not os.path.exists(SFACE): return {"model": "sface", "status": "no-model"}
    raw = _yunet_raw(img, score_thr)
    faces = _yunet(img, score_thr)
    feats = _sface_feats(img, raw)
    sims = []
    for i in range(len(feats)):
        row = []
        for j in range(len(feats)):
            row.append(round(_cos(feats[i], feats[j]), 3))
        sims.append(row)
    return {"model": "sface", "task": "face-recognition", "count": len(faces),
            "embedding_dim": int(feats[0].shape[0]) if feats and feats[0] is not None else 0,
            "similarity_matrix": sims}

def ollama_member(img_path, model="moondream", prompt="Describe this image in detail: people, actions, setting, text, mood."):
    try:
        urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3).read()
    except Exception as e:
        return {"model": model, "status": f"ollama-unavailable: {e}"}
    import base64
    b64 = base64.b64encode(open(img_path, "rb").read()).decode()
    payload = json.dumps({"model": model, "prompt": prompt, "images": [b64], "stream": False}).encode()
    req = urllib.request.Request(OLLAMA + "/api/generate", data=payload, headers={"Content-Type": "application/json"})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
        return {"model": model, "task": "describe", "opinion": resp.get("response", "").strip()}
    except Exception as e:
        return {"model": model, "status": f"generate-failed: {e}"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--model", default="moondream")
    ap.add_argument("--thr", type=float, default=0.6)
    a = ap.parse_args()
    council = {"image": os.path.basename(a.image), "opinions": []}
    council["opinions"].append(yunet_member(a.image, a.thr))
    council["opinions"].append(sface_member(a.image, a.thr))
    if not a.no_vlm:
        council["opinions"].append(ollama_member(a.image, a.model))
    faces = [o for o in council["opinions"] if o.get("task") == "face-detection"]
    council["aggregate"] = {
        "face_count": faces[0]["count"] if faces else 0,
        "models_live": [o["model"] for o in council["opinions"] if "status" not in o],
        "n_opinions": len(council["opinions"]),
    }
    if a.json:
        print(json.dumps(council, indent=2))
    else:
        print(f"=== COUNCIL: {council['image']} ===")
        for o in council["opinions"]:
            if "opinion" in o: print(f"[{o['model']}] {o['opinion'][:500]}")
            elif o.get("task") == "face-recognition": print(f"[{o['model']}] {o.get('count',0)} face(s), embedding_dim={o.get('embedding_dim','-')}, similarity_matrix={o.get('similarity_matrix')}")
            elif o.get("faces"): print(f"[{o['model']}] {o['count']} face(s): {o['faces'][:4]}")
            else: print(f"[{o.get('model')}] {o.get('status')}")
        print(f"--- aggregate: {council['aggregate']['face_count']} face(s), models: {council['aggregate']['models_live']} ---")

if __name__ == "__main__":
    main()
