# Crop disease detector (live demo)

Streamlit demo of a hybrid **Swin Transformer + Vision Transformer** crop leaf disease
classifier, built as a B.Tech final-year project. Upload a maize, rice or tomato leaf photo
and it returns the three most likely classes with confidence scores.

## Live app

_Add the streamlit.app link here after the first deploy._

## How it works

- The trained model is `vit_base_patch16_224` and `swin_tiny_patch4_window7_224` (timm), both
  frozen during training, with their 768-dim features concatenated into a `Linear(1536 -> 30)`
  head. Same architecture as the training notebook.
- For this demo the two backbones run as **ONNX Runtime** graphs, dynamically quantised to
  int8, and the head is applied in numpy. That keeps the install small (no PyTorch) and the
  app inside Streamlit Community Cloud's memory limits.
- Nothing large lives in this repo: `classes.json`, `vit_int8.onnx` (89 MB), `swin_int8.onnx`
  (31 MB) and `head.npz` are downloaded on first run from the public model repo
  <https://huggingface.co/Manikorada/crop-disease-swin-vit>. The original 453 MB PyTorch
  checkpoint and its bf16 copy are there too.
- Checked against the original fp32 PyTorch model: identical top-1 on held-out validation
  images, and a 58.1% -> 55.4% shift on the one genuinely ambiguous Rice Blast photo.

## Classes (30)

Maize (6): Cercospora leaf spot, Common rust, Ear rot, Gray leaf spot, Northern leaf blight, healthy.
Rice (12): Bacterial leaf blight, Blast, Brown spot, Hispa, Leaf smut, Neck blast, Sheath blight, Tungro, healthy, leaf blast, leaf scald, narrow brown spot.
Tomato (12): Bacterial spot, Brown spot, Early blight, Late blight, Leaf curl, Leaf mold, Septoria leaf spot, Spider mites (two-spotted), Target spot, Tomato yellow leaf curl virus, Tomato mosaic virus, healthy.

## Honest limits

The model only knows those 30 classes on those three crops. Another crop, a nutrient problem,
pesticide damage or several diseases in one photo can still produce a confident-looking answer.
This is a learning demo, not agronomic advice.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Training code and Flask app

<https://github.com/mani-korada/A-Hybrid-Swin-Transformer-ViT-Model-for-Multi-Crop-Disease-Detection>
