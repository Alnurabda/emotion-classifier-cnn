import json, numpy as np
from pathlib import Path
from PIL import Image

import streamlit as st
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
import pandas as pd

# ---------- Config ----------
MODEL_PATH = Path("best_emotion_cnn.pt")
CLASS_PATH = Path("class_names.json")
IMG_SIZE   = 128
IN_CH      = 1
TOPK       = 3

# ---------- Model (UPDATED to match training code) ----------
class EmotionCNN(nn.Module):
    def __init__(self, num_classes, in_ch=IN_CH):
        super().__init__()

        # Convolutional feature extractor
        self.features = nn.Sequential(
            # ----- Block 1 -----
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 128 -> 64
            nn.Dropout(0.1),

            # ----- Block 2 -----
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 64 -> 32
            nn.Dropout(0.1),

            # ----- Block 3 -----
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32 -> 16
            nn.Dropout(0.1),
        )

        # Global pooling (makes the spatial size 1x1)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classifier head (same as in your training code)
        self.classifier = nn.Sequential(
            nn.Flatten(),             # [B, 128, 1, 1] -> [B, 128]
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x

# ---------- Transforms ----------
def make_tfms():
    if IN_CH == 1:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

@st.cache_resource
def load_model_and_classes_safe():
    # existence checks
    missing = []
    if not MODEL_PATH.exists():
        missing.append(str(MODEL_PATH))
    if not CLASS_PATH.exists():
        missing.append(str(CLASS_PATH))
    if missing:
        raise FileNotFoundError(
            f"Missing files: {', '.join(missing)}. Place them next to this script."
        )

    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    num_classes = len(class_names)

    device = torch.device("cpu")  # Streamlit: use CPU
    model = EmotionCNN(num_classes=num_classes)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, class_names, device

def predict_pil_image(model, device, tfms, class_names, pil_img, topk=TOPK):
    x = tfms(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    idx = int(probs.argmax())
    pred, conf = class_names[idx], float(probs[idx])
    topk_idx = np.argsort(probs)[::-1][:topk]
    topk_labels = [class_names[i] for i in topk_idx]
    topk_probs  = [float(probs[i]) for i in topk_idx]
    return pred, conf, topk_labels, topk_probs

def main():
    st.set_page_config(page_title="Emotion Classifier", page_icon="🙂", layout="centered")
    st.title("🙂 Emotion Classifier")
    st.caption("Upload a face/expression image to get a prediction.")

    # load model with error display
    try:
        model, CLASS_NAMES, device = load_model_and_classes_safe()
        tfms = make_tfms()
    except Exception as e:
        st.error("Couldn’t load model/classes.")
        st.exception(e)
        st.stop()

    with st.expander("Model info", expanded=False):
        st.code(f"IMG_SIZE={IMG_SIZE}, IN_CH={IN_CH}\nClasses={CLASS_NAMES}")

    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if not uploaded:
        st.info("Upload an image to get a prediction.")
        return

    pil_img = Image.open(uploaded)
    st.image(pil_img, caption="Uploaded", use_container_width=True)

    # match training: grayscale (1 channel) input
    pil_for_model = pil_img.convert("L" if IN_CH == 1 else "RGB")

    try:
        pred, conf, topk_labels, topk_probs = predict_pil_image(
            model, device, tfms, CLASS_NAMES, pil_for_model, topk=TOPK
        )
    except Exception as e:
        st.error("Inference failed.")
        st.exception(e)
        st.stop()

    st.subheader(f"Prediction: **{pred}**")
    st.write(f"Confidence: **{conf*100:.1f}%**")
    df = pd.DataFrame({"class": topk_labels, "probability": topk_probs}).set_index("class")
    st.bar_chart(df)

if __name__ == "__main__":
    main()
