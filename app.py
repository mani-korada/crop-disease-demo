"""Streamlit demo for the hybrid Swin + ViT crop disease classifier.

The weights live in a public Hugging Face model repo and are downloaded on first use,
so no token or large file lives in this repository.
"""

import json
import os
import tempfile
import urllib.request

import numpy as np
import streamlit as st
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

REPO_ID = "Manikorada/crop-disease-swin-vit"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/main"
IMG_SIZE = 224
LOW_CONFIDENCE = 0.65

TRAINED_NOTE = (
    "Trained on 30 classes across **maize, rice and tomato** leaves only "
    "(for example Tomato Lateblight, Rice Blast, Maize Gray Leaf Spot). "
    "A leaf from another crop, or a problem the model never saw, can still come back "
    "with a confident-looking answer. Treat this as a demo, not a diagnosis."
)


class HybridSwinViT(nn.Module):
    """Swin-Tiny + ViT-Base feature concat, same as the training notebook."""

    def __init__(self, num_classes):
        super().__init__()
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        self.swin = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
        self.fc = nn.Linear(768 + 768, num_classes)

    def forward(self, x):
        return self.fc(torch.cat((self.vit(x), self.swin(x)), dim=1))


def download(filename):
    target = os.path.join(tempfile.gettempdir(), filename)
    if not os.path.exists(target) or os.path.getsize(target) == 0:
        urllib.request.urlretrieve(f"{BASE_URL}/{filename}", target)
    return target


@st.cache_resource(show_spinner="Loading model (first run downloads the 227 MB checkpoint)...")
def load_model():
    classes = json.load(open(download("classes.json")))
    # The checkpoint is stored in bf16 so the app fits inside the free tier's memory.
    # Predictions match the fp32 weights; only the memory footprint changes.
    torch.set_default_dtype(torch.bfloat16)
    model = HybridSwinViT(len(classes))
    state = torch.load(download("model_bf16.pth"), map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state)
    del state
    model.eval()
    torch.set_num_threads(1)
    return model, classes


PREPROCESS = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def pretty(name):
    crop, _, rest = name.partition("_")
    disease = " ".join(part for part in rest.split("_") if part)
    return f"{crop}: {disease}" if disease else crop


def predict(image, model, classes):
    x = PREPROCESS(image.convert("RGB")).unsqueeze(0).to(torch.bfloat16)
    with torch.inference_mode():
        probs = torch.softmax(model(x).float(), dim=1)[0]
    top = torch.topk(probs, k=3)
    rows = [(pretty(classes[i]), float(p)) for p, i in zip(top.values.tolist(), top.indices.tolist())]
    return rows, float(top.values[0])


st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿")
st.title("Crop disease detector")
st.write(
    "Upload a photo of a **maize, rice or tomato** leaf. A hybrid Swin Transformer + "
    "Vision Transformer model (30 crop/disease classes) returns the most likely disease "
    "with a confidence score."
)

model, classes = load_model()

uploaded = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded)
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Your leaf", use_container_width=True)
    with col2:
        rows, best = predict(image, model, classes)
        top_name = rows[0][0].replace(": ", " ")
        if best < LOW_CONFIDENCE:
            st.warning(
                f"**Weak guess: {top_name}, only {best * 100:.1f}% confident.** "
                "The model is not sure which of the classes fits this leaf, so treat the "
                "ranking below as a hint rather than an answer."
            )
        else:
            st.success(f"**Most likely: {top_name} ({best * 100:.1f}% confident).**")
        st.write("Top 3:")
        for name, prob in rows:
            st.progress(min(max(prob, 0.0), 1.0), text=f"{name} - {prob * 100:.1f}%")
else:
    st.info("Pick a photo to get a prediction.")

st.divider()
st.caption(TRAINED_NOTE)
st.caption(
    "Model: `swin_tiny_patch4_window7_224` + `vit_base_patch16_224`, 224x224 input, "
    "frozen backbones with a 1536 -> 30 linear head, loaded in bf16 to fit the free tier. Weights: "
    f"https://huggingface.co/{REPO_ID}"
)
