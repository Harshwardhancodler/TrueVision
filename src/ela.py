"""Error Level Analysis + noise-residual features (OpenCV / Pillow only)."""
import io
import numpy as np
from PIL import Image

def ela_image(pil_img, quality=90, scale=15):
    """Recompress as JPEG and amplify the difference. Edited regions glow."""
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(pil_img.convert("RGB"), dtype=np.int16)
                  - np.asarray(recompressed, dtype=np.int16))
    ela = np.clip(diff * scale, 0, 255).astype(np.uint8)
    return Image.fromarray(ela), float(diff.mean())

def noise_image(pil_img):
    """Noise residual = image - median-blurred image (OpenCV if present)."""
    arr = np.asarray(pil_img.convert("RGB"))
    try:
        import cv2
        blurred = cv2.medianBlur(arr, 5)
    except Exception:
        from PIL import ImageFilter
        blurred = np.asarray(pil_img.convert("RGB").filter(ImageFilter.MedianFilter(5)))
    residual = np.clip(np.abs(arr.astype(np.int16) - blurred.astype(np.int16)) * 8, 0, 255)
    return Image.fromarray(residual.astype(np.uint8)), float(residual.mean())
