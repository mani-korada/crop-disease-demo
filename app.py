"""Multi-page Streamlit demo for the hybrid Swin + ViT crop disease classifier.

Pages mirror the original Flask college project: Home, About, Sign up, Log in, Detect
(upload) and Result, with Detect and Result behind a login. Model work lives in model.py
and the account store in auth.py.
"""

import io
import os

import streamlit as st
from PIL import Image

import auth
import model

HERE = os.path.dirname(os.path.abspath(__file__))

EXAMPLES = {
    "tomato": ("examples/tomato_leaf.jpg", "Tomato leaf"),
    "maize": ("examples/maize_leaf.jpg", "Maize leaf"),
    "rice": ("examples/rice_leaf.jpg", "Rice leaf"),
}

PUBLIC_PAGES = ["Home", "About", "Sign up", "Log in"]
PRIVATE_PAGES = ["Home", "About", "Detect", "Result"]

st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿")


# --------------------------------------------------------------------------- helpers
def current_user():
    return st.session_state.get("user")


def go(page):
    st.session_state["_goto"] = page
    st.rerun()


def log_out():
    st.session_state["user"] = None
    st.session_state["result"] = None
    st.session_state["example"] = None
    st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1
    st.session_state["nav"] = "Home"


def pick_example(key):
    # A fresh uploader key clears the widget, so the picked example is what gets used.
    st.session_state["example"] = key
    st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1


def png_bytes(image):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def require_login():
    st.warning("Please log in to run a prediction.")
    if st.button("Go to the log in page", key="guard_login"):
        go("Log in")
    return


def example_path(key):
    return os.path.join(HERE, EXAMPLES[key][0])


def img(image, caption=None):
    """st.image across Streamlit versions: width= is current, use_container_width is older."""
    try:
        st.image(image, caption=caption, width="stretch")
    except TypeError:
        st.image(image, caption=caption, use_container_width=True)


# --------------------------------------------------------------------------- pages
def page_home():
    st.title("Crop disease detector")
    st.write(
        "Upload a photo of a **maize, rice or tomato** leaf. A hybrid Swin Transformer + "
        "Vision Transformer model (30 crop/disease classes) returns the most likely disease "
        "with a confidence score."
    )

    cols = st.columns(3)
    for col, key in zip(cols, EXAMPLES):
        with col:
            img(example_path(key), caption=EXAMPLES[key][1])

    st.subheader("How it works")
    st.markdown(
        "1. **Sign up** or **log in**.\n"
        "2. Open **Detect** and upload a leaf photo, or start from one of the examples.\n"
        "3. The **Result** page shows the top three classes with confidence scores."
    )

    if current_user():
        if st.button("Start a detection", key="home_detect", type="primary"):
            go("Detect")
    else:
        left, right = st.columns(2)
        with left:
            if st.button("Log in", key="home_login", type="primary"):
                go("Log in")
        with right:
            if st.button("Create an account", key="home_signup"):
                go("Sign up")


def page_about():
    st.title("About this project")
    st.write(
        "This is the live demo of a B.Tech final-year project: a hybrid **Swin Transformer + "
        "Vision Transformer** classifier for crop leaf diseases in maize, rice and tomato."
    )

    st.subheader("The model")
    st.markdown(
        "- Two ImageNet backbones from `timm`: `swin_tiny_patch4_window7_224` and "
        "`vit_base_patch16_224`, both frozen during training.\n"
        "- Their 768-dim features are concatenated into a `Linear(1536 -> 30)` head.\n"
        "- Input 224x224, trained on 30 classes across the three crops.\n"
        "- For this deployment the backbones run as int8 **ONNX Runtime** graphs and the head "
        "is applied in numpy, so the app needs no PyTorch and fits the free hosting tier."
    )

    st.subheader("Pages")
    st.markdown(
        "- **Home** - what the demo does and the three example leaves.\n"
        "- **About** - this page.\n"
        "- **Sign up / Log in** - a demo account; predictions are behind a login.\n"
        "- **Detect** - upload a leaf photo or pick an example.\n"
        "- **Result** - the top three classes with confidence scores."
    )

    st.subheader("Code and weights")
    st.markdown(
        "- Training code and the original Flask app: "
        "[A-Hybrid-Swin-Transformer-ViT-Model-for-Multi-Crop-Disease-Detection]"
        "(https://github.com/mani-korada/A-Hybrid-Swin-Transformer-ViT-Model-for-Multi-Crop-Disease-Detection)\n"
        "- This demo: [crop-disease-demo](https://github.com/mani-korada/crop-disease-demo)\n"
        f"- Model weights: [Manikorada/{model.REPO_ID.split('/')[-1]}]"
        f"(https://huggingface.co/{model.REPO_ID})"
    )

    st.divider()
    st.caption(model.TRAINED_NOTE)


def page_signup():
    st.title("Sign up")
    st.write("Create an account for the demo. It lives only for this session of the app.")

    with st.form("signup_form"):
        fullname = st.text_input("Full name", key="su_fullname")
        username = st.text_input("Username", key="su_username")
        email = st.text_input("Email", key="su_email")
        password = st.text_input("Password", type="password", key="su_password")
        confirm = st.text_input("Confirm password", type="password", key="su_confirm")
        submitted = st.form_submit_button("Create account", type="primary")

    if submitted:
        if password != confirm:
            st.error("The two passwords do not match.")
            return
        error = auth.create_user(fullname, username, email, password)
        if error:
            st.error(error)
            return
        st.session_state["new_username"] = username.strip()
        go("Log in")

    st.caption("Already have an account? Use **Log in** in the sidebar.")


def page_login():
    st.title("Log in")
    st.write("Log in to open the Detect page.")

    with st.form("login_form"):
        username = st.text_input(
            "Username", value=st.session_state.get("new_username", ""), key="li_username"
        )
        password = st.text_input("Password", type="password", key="li_password")
        submitted = st.form_submit_button("Log in", type="primary")

    if submitted:
        account = auth.check_user(username, password)
        if account is None:
            st.error("Wrong username or password.")
        else:
            st.session_state["user"] = account
            go("Detect")

    st.info("Just looking around? Use the demo account **demo** / **demo1234**.")
    st.caption("No account yet? Use **Sign up** in the sidebar.")


def page_detect():
    st.title("Detect a disease")
    st.write("Upload a leaf photo, or start from one of the three examples.")

    uploaded = st.file_uploader(
        "Leaf photo",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"uploader_{st.session_state.get('upload_round', 0)}",
    )

    st.write("**Or try an example:**")
    cols = st.columns(3)
    for col, key in zip(cols, EXAMPLES):
        with col:
            img(example_path(key), caption=EXAMPLES[key][1])
            st.button(
                "Use this leaf",
                key=f"ex_{key}",
                on_click=pick_example,
                args=(key,),
            )

    image = None
    source = None
    if uploaded is not None:
        image = Image.open(uploaded)
        source = uploaded.name
    elif st.session_state.get("example"):
        key = st.session_state["example"]
        image = Image.open(example_path(key))
        source = EXAMPLES[key][1]

    if image is None:
        st.info("Pick a photo or an example to continue.")
        return

    left, right = st.columns(2)
    with left:
        img(image, caption=source)
    with right:
        st.write("Ready when you are.")
        if st.button("Predict", key="predict", type="primary"):
            with st.spinner("Running the model..."):
                rows, best = model.predict(image, model.load_model())
            st.session_state["result"] = {
                "image": png_bytes(image),
                "source": source,
                "rows": rows,
                "best": best,
            }
            go("Result")


def page_result():
    st.title("Result")
    result = st.session_state.get("result")
    if not result:
        st.info("No prediction yet. Upload a leaf on the Detect page first.")
        if st.button("Go to Detect", key="result_to_detect"):
            go("Detect")
        return

    rows, best = result["rows"], result["best"]
    confident = best >= model.LOW_CONFIDENCE

    left, right = st.columns(2)
    with left:
        img(io.BytesIO(result["image"]), caption=result["source"])
    with right:
        if confident:
            st.success(f"**{rows[0][0]}**")
            st.metric("Confidence", f"{best * 100:.1f}%")
        else:
            st.warning("**It was not the crop I had trained on.**")
            st.write(
                f"The best match is only {best * 100:.1f}% confident, below the "
                f"{model.LOW_CONFIDENCE * 100:.0f}% cut-off, so the model is not reporting a "
                "disease for this photo."
            )

    st.write("**Top 3 matches**" if confident else "**Closest classes, for reference**")
    for name, prob in rows:
        st.progress(min(max(prob, 0.0), 1.0), text=f"{name} - {prob * 100:.1f}%")

    st.divider()
    st.caption(model.TRAINED_NOTE)
    st.caption(
        "Model: `swin_tiny_patch4_window7_224` + `vit_base_patch16_224` (both frozen during "
        "training), 224x224 input, a 1536 -> 30 linear head, served with ONNX Runtime in int8. "
        f"Weights: https://huggingface.co/{model.REPO_ID}"
    )
    if st.button("Detect another leaf", key="again"):
        st.session_state["result"] = None
        go("Detect")


# --------------------------------------------------------------------------- router
auth.ensure_store()

# Buttons set _goto and rerun; apply it before the navigation widget is built.
if "_goto" in st.session_state:
    st.session_state["nav"] = st.session_state.pop("_goto")

signed_in = current_user() is not None
pages = PRIVATE_PAGES if signed_in else PUBLIC_PAGES
if st.session_state.get("nav") not in pages:
    st.session_state["nav"] = "Home"

with st.sidebar:
    st.markdown("## 🌿 Crop disease detector")
    page = st.radio("Pages", pages, key="nav", label_visibility="collapsed")
    st.divider()
    if signed_in:
        st.caption(f"Signed in as **{current_user()['fullname']}** (@{current_user()['username']})")
        st.button("Log out", key="logout", on_click=log_out)
    else:
        st.caption("Log in to run a prediction.")

if page == "Home":
    page_home()
elif page == "About":
    page_about()
elif page == "Sign up":
    page_signup()
elif page == "Log in":
    page_login()
elif page == "Detect":
    if signed_in:
        page_detect()
    else:
        require_login()
elif page == "Result":
    if signed_in:
        page_result()
    else:
        require_login()
