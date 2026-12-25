"""Smoke tests that need only numpy+Pillow (no torch download):
   python -m pytest tests/ -q   or   python tests/test_smoke.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image
from src.ela import ela_image, noise_image

def test_ela_and_noise():
    img = Image.new("RGB", (128, 128), (120, 80, 40))
    ela, score = ela_image(img)
    noise, nscore = noise_image(img)
    assert ela.size == (128, 128) and noise.size == (128, 128)
    assert score >= 0 and nscore >= 0

if __name__ == "__main__":
    test_ela_and_noise(); print("smoke ok")
