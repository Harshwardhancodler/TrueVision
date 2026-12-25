"""CNN classifier: ResNet18 backbone, 2-class head (authentic / forged)."""
import torch
import torch.nn as nn
from torchvision import models

CLASSES = ["authentic", "forged"]

def build_model(pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net

def load_model(path=None, device="cpu"):
    """Load trained weights if given/exists, else pretrained demo model."""
    import os
    trained = bool(path and os.path.exists(path))
    model = build_model(pretrained=not trained)
    if trained:
        state = torch.load(path, map_location=device)
        model.load_state_dict(state.get("model", state))
    model.to(device).eval()
    return model, trained
