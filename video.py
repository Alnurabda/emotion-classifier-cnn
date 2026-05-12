import json
import numpy as np
from collections import deque
from pathlib import Path
from typing import Deque

import av
import cv2
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode, RTCConfiguration
from torchvision import transforms
import PIL.Image as Image

# --------------------------
# Config
# --------------------------
MODEL_PATH = Path("best_emotion_cnn.pt")
CLASS_PATH = Path("class_names.json")
IMG_SIZE   = 128     # must match training
IN_CH      = 1       # 1 if trained on grayscale, 3 if RGB
TOPK       = 3
SMOOTH_N   = 8       # frames for moving average smoothing

# --------------------------
# Model def (UPDATED to match training)
# --------------------------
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

        # Global pooling to 1x1
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classifier head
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

# --------------------------
# Preprocessing
# --------------------------
if IN_CH == 1:
    base_tfms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
else:
    base_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

@st.cache_resource
def load_model_and_classes():
    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError("Place best_emotion_cnn.pt and class_names.json next to this script.")

    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    model = EmotionCNN(num_classes=len(class_names))
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, class_names

model, CLASS_NAMES = load_model_and_classes()

def infer_probs(frame_bgr: np.ndarray) -> np.ndarray:
    """
    frame_bgr: HxWx3 (OpenCV BGR)
    returns: 1D numpy array of probabilities (len = num_classes)
    """
    # BGR -> RGB
    if IN_CH == 1:
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # make it 3-channel RGB for transforms (then Grayscale() will handle it)
        pil_like = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2RGB)
    else:
        pil_like = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    img = Image.fromarray(pil_like)

    x = base_tfms(img).unsqueeze(0)  # [1, C, H, W]
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    return probs

def draw_overlay(frame_bgr: np.ndarray, label: str, conf: float) -> np.ndarray:
    """
    Draw the prediction on the frame (in-place).
    """
    h, w = frame_bgr.shape[:2]
    text = f"{label}: {conf*100:.1f}%"
    # background rectangle
    cv2.rectangle(frame_bgr, (0, 0), (w, 40), (0, 0, 0), thickness=-1)
    # text
    cv2.putText(frame_bgr, text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    return frame_bgr

# Optional: STUN server config to help with WebRTC in some networks
RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

class EmotionProcessor(VideoProcessorBase):
    def __init__(self):
        self.prob_history: Deque[np.ndarray] = deque(maxlen=SMOOTH_N)
        self.enable_smoothing = True

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # Convert to OpenCV BGR
        img = frame.to_ndarray(format="bgr24")

        # Inference
        probs = infer_probs(img)

        # Smoothing
        if self.enable_smoothing and len(self.prob_history) > 0:
            self.prob_history.append(probs)
            probs_disp = np.mean(self.prob_history, axis=0)
        else:
            self.prob_history.append(probs)
            probs_disp = probs

        idx = int(np.argmax(probs_disp))
        label = CLASS_NAMES[idx]
        conf  = float(probs_disp[idx])

        # Draw overlay
        out = draw_overlay(img, label, conf)

        return av.VideoFrame.from_ndarray(out, format="bgr24")

def main():
    st.set_page_config(page_title="Emotion Classifier (Webcam)",
                       page_icon="🎥", layout="centered")
    st.title("🎥 Real-time Emotion Classification")
    st.caption("Allow camera access when prompted. The model runs on CPU.")

    with st.sidebar:
        st.write("Settings")
        st.write(f"Classes: {CLASS_NAMES}")
        st.write(f"IMG_SIZE={IMG_SIZE}, IN_CH={IN_CH}")
        smoothing = st.checkbox("Smooth predictions", value=True)
        st.info("Tip: good lighting & centered face help a lot.")

    # Start webcam
    ctx = webrtc_streamer(
        key="emotion-webrtc",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=EmotionProcessor,
        async_processing=True,
    )

    # Hook the toggle to processor
    if ctx and ctx.video_processor:
        ctx.video_processor.enable_smoothing = smoothing

if __name__ == "__main__":
    main()
