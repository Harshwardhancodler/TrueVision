"""TrueVision Gradio app:  python app.py  ->  http://127.0.0.1:7860"""
import gradio as gr
from src.predict_core import TrueVision

engine = TrueVision()

def analyse(image):
    if image is None:
        return "Upload an image first.", None, None, None
    r = engine.predict(image)
    mode = "trained model" if r["trained"] else "DEMO mode (untrained head - train first, see README)"
    text = (f"Verdict: {r['verdict'].upper()}  ({r['confidence']:.1%} confidence)\n"
            f"Authentic {r['probs']['authentic']:.1%} | Forged {r['probs']['forged']:.1%}\n"
            f"ELA score {r['ela_score']:.2f} | Noise score {r['noise_score']:.2f}\n"
            f"Faces: {len(r['faces'])} ({r['face_backend']}) | Mode: {mode}")
    return text, r["gradcam_image"], r["ela_image"], r["face_image"]

demo = gr.Interface(
    fn=analyse,
    inputs=gr.Image(type="pil", label="Upload image"),
    outputs=[gr.Textbox(label="Result"), gr.Image(label="Grad-CAM"),
             gr.Image(label="ELA map"), gr.Image(label="Faces")],
    title="TrueVision - Image Forgery Detection",
    description="CNN (ResNet18) + ELA + MTCNN/Haar faces + Grad-CAM. Demo mode until trained (see README).",
)

if __name__ == "__main__":
    demo.launch()
