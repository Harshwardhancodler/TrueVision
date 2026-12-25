"""Face detection: MTCNN (facenet-pytorch) with OpenCV Haar fallback."""
import numpy as np
from PIL import Image, ImageDraw

def detect_faces(pil_img):
    """Return (list of [x1,y1,x2,y2], backend_name)."""
    img = pil_img.convert("RGB")
    try:
        from facenet_pytorch import MTCNN
        boxes, _ = MTCNN(keep_all=True)(img)
        if boxes is not None:
            return [[float(v) for v in b] for b in boxes], "MTCNN"
        return [], "MTCNN"
    except Exception:
        pass
    try:
        import cv2
        gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        found = cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        return [[float(x), float(y), float(x + w), float(y + h)] for x, y, w, h in found], "Haar"
    except Exception:
        return [], "none"

def draw_faces(pil_img, boxes):
    out = pil_img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for x1, y1, x2, y2 in boxes:
        d.rectangle([x1, y1, x2, y2], outline=(255, 60, 60), width=3)
    return out
