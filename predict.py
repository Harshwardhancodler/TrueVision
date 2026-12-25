"""CLI:  python predict.py --image samples/test.jpg [--weights models/truevision.pth]"""
import argparse, json
from PIL import Image
from src.predict_core import TrueVision

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default="models/truevision.pth")
    ap.add_argument("--out-prefix", default="result")
    a = ap.parse_args()
    r = TrueVision(a.weights).predict(Image.open(a.image))
    r["gradcam_image"].save(f"{a.out_prefix}_gradcam.png")
    r["ela_image"].save(f"{a.out_prefix}_ela.png")
    print(json.dumps({k: r[k] for k in
          ["verdict", "confidence", "probs", "trained", "ela_score", "noise_score", "face_backend"]},
          indent=2))
    print(f"Saved {a.out_prefix}_gradcam.png, {a.out_prefix}_ela.png")
