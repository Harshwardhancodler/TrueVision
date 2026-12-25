# TrueVision — Image Forgery Detection

Detect whether an image is **authentic** or **forged/manipulated**, with visual explanations.

Built by Harshwardhan Anil Patil (2026 B.Tech CSE, AI & Analytics, MIT-ADT Pune).

## What it does
- **CNN classifier** (PyTorch, ResNet18 backbone) — authentic vs forged
- **Error Level Analysis (ELA)** + noise-residual features (OpenCV) — spliced/edited regions recompress differently
- **Face detection** — MTCNN (`facenet-pytorch`) with OpenCV Haar-cascade fallback, so face-region forgery can be inspected
- **Grad-CAM** heatmap — shows *where* the model sees manipulation
- **Gradio web UI** — upload an image, get verdict, confidence, ELA map, Grad-CAM overlay, face boxes

## Architecture
```
Image ─┬─> Resize 224x224 ─> ResNet18 (pretrained, fine-tuned head) ─> Authentic/Forged + confidence
       ├─> ELA (JPEG recompress diff, OpenCV) ─> ELA map (visual + optional input channel)
       ├─> Noise residual (median blur diff) ─> noise map
       ├─> MTCNN / Haar ─> face boxes
       └─> Grad-CAM on last conv block ─> heatmap overlay
```

## Setup
```bash
cd truevision
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the demo (no training needed to see UI)
```bash
python app.py
# open http://127.0.0.1:7860
```
Without trained weights (`models/truevision.pth`) the app runs in **demo mode**:
ELA, noise, face detection and Grad-CAM pipeline work, but the CNN verdict uses
ImageNet-pretrained features with an untrained head — treat the score as a
pipeline demo, **not** a reliable forgery verdict.

## Train (needed for real accuracy)
Honest note: **this repo ships no dataset and no trained forgery weights.**
A forgery detector is only as good as its training data. Use a public dataset, e.g.:
- CASIA v2.0 (splicing/copy-move) — request from CASIA
- Columbia Uncompressed Image Splicing Dataset
- IMD2020 / FantasticReality / FaceForensics++ (face manipulation)

Layout:
```
data/authentic/*.jpg
data/forged/*.jpg
```
Then:
```bash
python train.py --data data --epochs 15 --batch 32 --lr 1e-4
# saves models/truevision.pth + prints val accuracy / confusion matrix
python predict.py --image samples/test.jpg
python app.py   # now uses trained weights automatically
```

## Project structure
```
app.py            Gradio UI
train.py          training loop (augmentation, val split, checkpoint)
predict.py        CLI single-image prediction + Grad-CAM/ELA outputs
src/model.py      ResNet18 classifier
src/ela.py        ELA + noise features (OpenCV)
src/face.py       MTCNN with Haar fallback
src/gradcam.py    Grad-CAM implementation
src/predict_core.py  shared inference used by app.py and predict.py
tests/test_smoke.py  syntax / ELA / model-shape smoke tests (no downloads)
```

## Limitations
- No bundled dataset/weights (licensing + size); demo-mode scores are not verdicts.
- ELA is weak on PNG/screenshots/recompressed social-media images.
- Train on data matching your target manipulation type (splicing vs face-swap vs copy-move).

## License
MIT — for learning/portfolio use.
