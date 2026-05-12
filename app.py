# app.py
import json
import io
from pathlib import Path
from typing import List
from collections import deque

import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
import pandas as pd
import numpy as np
import cv2
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode, RTCConfiguration

# ==========================
# Front-end config (no model rewrite)
# ==========================
WEIGHTS_PATH = Path("best_emotion_cnn.pt")
CLASS_NAMES_PATH = Path("class_names.json")
IMG_SIZE = 128      # <-- set to your training size
IN_CH = 1           # <-- 1 if your model expects grayscale, else 3
TOPK = 3
SMOOTH_N = 8        # webcam moving-average window

st.set_page_config(page_title="Emotion Classifier", page_icon="😊", layout="centered")
st.markdown("""
<style>
.pred-label {font-size: 1.75rem; font-weight: 700}
</style>
""", unsafe_allow_html=True)

# ---------------------------
# Helper: preprocessing (match training)
# ---------------------------
def get_transform(img_size: int = IMG_SIZE, in_ch: int = IN_CH):
    if in_ch == 1:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

# ---------------------------
# Helper: class names
# ---------------------------
def load_class_names(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name} next to app.py")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # support {"0": "angry", ...}
        data = [v for k, v in sorted(data.items(), key=lambda kv: int(kv[0]))]
    return list(data)

# ---------------------------
# Model loader (no model rewrite)
# ---------------------------
@st.cache_resource(show_spinner=False)
def load_model_and_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Try TorchScript first
    try:
        model = torch.jit.load(str(WEIGHTS_PATH), map_location=device)
        model.eval()
        return model, device
    except Exception:
        pass

    # 2) Try importing your model factory/class from script.py
    try:
        try:
            # Preferred: factory you define in script.py
            from script import build_model  # returns initialized nn.Module
            model = build_model()
        except Exception:
            # Fallback: import class and instantiate with num_classes
            from script import EmotionCNN  # your class name
            class_names_local = load_class_names(CLASS_NAMES_PATH)
            model = EmotionCNN(num_classes=len(class_names_local))

        state = torch.load(WEIGHTS_PATH, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        try:
            model.load_state_dict(state, strict=True)
        except Exception:
            # If a full model object was saved instead of state_dict
            model = state
        model.to(device).eval()
        return model, device
    except Exception as e:
        st.error(
            "Couldn't construct the model. Provide either a TorchScript file "
            "(best_emotion_cnn.pt) or implement build_model()/EmotionCNN in script.py.\n\n"
            f"Loader error: {e}"
        )
        raise

# ---------------------------
# Inference (single image)
# ---------------------------
@torch.inference_mode()
def predict(img: Image.Image, model, device, class_names: List[str]):
    tfm = get_transform()
    x = tfm(img.convert("L" if IN_CH == 1 else "RGB")).unsqueeze(0).to(device)
    logits = model(x)
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    top_idx = int(probs.argmax())
    return class_names[top_idx], probs

# ---------------------------
# Real-time helpers (webcam)
# ---------------------------
@torch.inference_mode()
def infer_probs_from_bgr(model, device, frame_bgr: np.ndarray) -> np.ndarray:
    # Use the SAME preprocessing as the uploader path
    tfm = get_transform()
    if IN_CH == 1:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    x = tfm(pil_img).unsqueeze(0).to(device)
    logits = model(x)
    return F.softmax(logits, dim=1).detach().cpu().numpy()[0]

def draw_overlay(frame_bgr: np.ndarray, label: str, conf: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    cv2.rectangle(frame_bgr, (0, 0), (w, 48), (0, 0, 0), thickness=-1)
    txt = f"{label}: {conf*100:.1f}%"
    cv2.putText(frame_bgr, txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)
    return frame_bgr

RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

# ---------------------------
# UI
# ---------------------------
with st.sidebar:
    st.header("About")
    st.write("Use **Upload Image** for a single prediction or **RealTime** for real-time emotions.")
    st.caption("Please smile")

st.title("😊 Emotion Classifier")

# Load once
class_names = load_class_names(CLASS_NAMES_PATH)
model, device = load_model_and_device()

tab_img, tab_cam = st.tabs(["Upload Image", "RealTime"])

# ---- Upload Image tab ----
with tab_img:
    uploaded = st.file_uploader(
        "Drag & drop an image or click to browse",
        type=["png", "jpg", "jpeg", "webp"],
    )

    if uploaded:
        image = Image.open(io.BytesIO(uploaded.read()))
        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("🔮 Predict emotion", use_container_width=True):
            with st.spinner("Analyzing..."):
                label, probs = predict(image, model, device, class_names)

            st.success("Prediction complete!")
            st.markdown(f"**Prediction:** <span class='pred-label'>{label}</span>", unsafe_allow_html=True)

            # Top-K chart
            try:
                df = pd.DataFrame({"emotion": class_names, "probability": probs}).sort_values(
                    "probability", ascending=False
                ).set_index("emotion")
                st.bar_chart(df)
                with st.expander("Show raw probabilities"):
                    st.dataframe(df.reset_index(), use_container_width=True)
            except Exception:
                st.write({name: float(p) for name, p in zip(class_names, probs)})
    else:
        st.info("Upload an image to get a prediction.")


with tab_cam:
    st.caption("Allow camera access when prompted. Runs on CPU.")
    smoothing_on = st.checkbox("Smooth predictions (moving average)", value=True)

    class EmotionProcessor(VideoProcessorBase):
        def __init__(self):
            self.hist = deque(maxlen=SMOOTH_N)

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img_bgr = frame.to_ndarray(format="bgr24")
            probs = infer_probs_from_bgr(model, device, img_bgr)

            if smoothing_on:
                self.hist.append(probs)
                disp = np.mean(self.hist, axis=0)
            else:
                disp = probs

            idx = int(np.argmax(disp))
            label = class_names[idx]
            conf = float(disp[idx])

            out = draw_overlay(img_bgr, label, conf)
            return av.VideoFrame.from_ndarray(out, format="bgr24")

    webrtc_streamer(
        key="emotion-webcam",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=EmotionProcessor,
        async_processing=True,
    )

st.caption("If results look off, double-check IMG_SIZE/IN_CH/Normalize to match training.")
