# Crop disease detector (live demo)

Streamlit demo of a hybrid **Swin Transformer + Vision Transformer** crop leaf disease
classifier, built as a B.Tech final-year project. Sign up, log in, upload a maize, rice or
tomato leaf photo and it returns the three most likely classes with confidence scores.

## Live app

<https://crop-disease-demo-bxmwczbeioxgjlbxyzadj6s.streamlit.app>

## Pages

The demo follows the pages of the original Flask app:

| Page | What it does |
| --- | --- |
| Home | What the demo does, the three example leaves, and the way in |
| About | The model, the pages, and links to the code and weights |
| Sign up | Full name, username, email, password |
| Log in | Username and password; Detect and Result are behind it |
| Detect | Upload a leaf photo, or pick one of the three examples, then Predict |
| Result | The verdict, the confidence, and the top three classes |
| Log out | In the sidebar once you are signed in |

A demo account is seeded so nobody has to sign up to look around: **demo** / **demo1234**.

Accounts live in a small SQLite file in the temp directory. Streamlit Community Cloud
containers are ephemeral, so that file is rebuilt on the next start (and the demo account
re-seeded); a signup from an earlier run just has to sign up again. Nothing crashes.

A prediction only reports a disease when the top class is at least 65% confident. Below
that the Result page says "It was not the crop I had trained on." instead.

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
