"""Shared inference: verdict + ELA + noise + faces + Grad-CAM."""
import torch
from PIL import Image
from torchvision import transforms
from .model import CLASSES, load_model
from .ela import ela_image, noise_image
from .face import detect_faces, draw_faces
from .gradcam import GradCAM, overlay

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class TrueVision:
    def __init__(self, weights="models/truevision.pth", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.trained = load_model(weights, self.device)
        self.cam = GradCAM(self.model)

    def predict(self, pil_img):
        img = pil_img.convert("RGB")
        tensor = TRANSFORM(img).unsqueeze(0).to(self.device)
        cam, logits = self.cam(tensor)
        probs = torch.softmax(logits, 1)[0].cpu().numpy()
        idx = int(probs.argmax())
        ela, ela_score = ela_image(img)
        noise, noise_score = noise_image(img)
        boxes, backend = detect_faces(img)
        return {
            "verdict": CLASSES[idx],
            "confidence": float(probs[idx]),
            "probs": {c: float(p) for c, p in zip(CLASSES, probs)},
            "trained": self.trained,
            "ela_image": ela, "ela_score": ela_score,
            "noise_image": noise, "noise_score": noise_score,
            "faces": boxes, "face_backend": backend,
            "face_image": draw_faces(img, boxes),
            "gradcam_image": overlay(img, cam),
        }
