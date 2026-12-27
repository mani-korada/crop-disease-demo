"""Model code for the hybrid Swin + ViT crop disease classifier.

The two frozen backbones run as int8 ONNX graphs and the 1536 -> 30 head is applied in
numpy, so the app needs no PyTorch. Weights are downloaded on first use from the public
Hugging Face model repo.
"""

import json
import os
import tempfile
import urllib.request

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

REPO_ID = "Manikorada/crop-disease-swin-vit"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/main"
IMG_SIZE = 224
LOW_CONFIDENCE = 0.65
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

TRAINED_NOTE = (
    "Trained on 30 classes across **maize, rice and tomato** leaves only "
    "(for example Tomato Lateblight, Rice Blast, Maize Gray Leaf Spot). "
    "A leaf from another crop, or a problem the model never saw, can still come back "
    "with a confident-looking answer. Treat this as a demo, not a diagnosis."
)


def download(filename):
    target = os.path.join(tempfile.gettempdir(), filename)
    if not os.path.exists(target) or os.path.getsize(target) == 0:
        urllib.request.urlretrieve(f"{BASE_URL}/{filename}", target)
    return target


@st.cache_resource(show_spinner="Loading model (first run downloads about 120 MB of weights)...")
def load_model():
    classes = json.load(open(download("classes.json")))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    vit = ort.InferenceSession(download("vit_int8.onnx"), opts, providers=["CPUExecutionProvider"])
    swin = ort.InferenceSession(download("swin_int8.onnx"), opts, providers=["CPUExecutionProvider"])
    head = np.load(download("head.npz"))
    return classes, vit, swin, head["weight"], head["bias"]


def preprocess(image):
    rgb = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[None]


def pretty(name):
    crop, _, rest = name.partition("_")
    disease = " ".join(part for part in rest.split("_") if part)
    return f"{crop}: {disease}" if disease else crop


def predict(image, model):
    """Return (top 3 [(label, probability)], best probability)."""
    classes, vit, swin, weight, bias = model
    x = preprocess(image)
    vit_feat = vit.run(None, {vit.get_inputs()[0].name: x})[0]
    swin_feat = swin.run(None, {swin.get_inputs()[0].name: x})[0]
    logits = np.concatenate([vit_feat, swin_feat], axis=1) @ weight.T + bias
    logits = logits[0] - logits[0].max()
    probs = np.exp(logits)
    probs = probs / probs.sum()

    top = np.argsort(-probs)[:3]
    rows = [(pretty(classes[i]), float(probs[i])) for i in top]
    return rows, float(probs[top[0]])
