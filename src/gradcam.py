"""Grad-CAM for the ResNet18 classifier (last conv block = layer4)."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.layer = target_layer or model.layer4[-1]
        self.activations = None
        self.gradients = None
        self.layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        self.layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def __call__(self, tensor, class_idx=None):
        self.model.zero_grad()
        logits = self.model(tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, logits.detach()

def overlay(pil_img, cam, alpha=0.45):
    """Blend heatmap over image (simple red-yellow colormap, no matplotlib needed)."""
    base = np.asarray(pil_img.convert("RGB").resize((224, 224)), dtype=np.float32)
    heat = np.zeros_like(base)
    heat[..., 0] = 255 * cam
    heat[..., 1] = 180 * cam * (1 - cam)
    blended = np.clip((1 - alpha) * base + alpha * heat, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
