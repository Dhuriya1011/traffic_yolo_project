"""Upload an image and inspect YOLO detections in a local Streamlit app."""
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_DIR / "runs" / "traffic_detector-8" / "weights" / "best.pt"

st.set_page_config(page_title="Traffic Object Detector", page_icon="🚦", layout="centered")
st.title("Traffic Object Detector")
st.write("Upload a road image to detect bicycles, buses, cars, motorbikes, and people.")

weights_text = st.text_input(
    "Model checkpoint (.pt)",
    value=str(DEFAULT_WEIGHTS),
    help="Use the best.pt file saved by training. You can paste another checkpoint path here.",
)
confidence = st.slider("Minimum confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])


@st.cache_resource(show_spinner="Loading the YOLO model...")
def load_model(weights_path: str):
    return YOLO(weights_path)


if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.subheader("Input image")
    st.image(image, use_container_width=True)

    if st.button("Detect objects", type="primary"):
        checkpoint = Path(weights_text.strip()).expanduser()
        if not checkpoint.is_file():
            st.error(f"Can't find model checkpoint: {checkpoint}\n\nTrain a model first or enter a valid best.pt path.")
        else:
            try:
                model = load_model(str(checkpoint.resolve()))
                with st.spinner("Running detection..."):
                    result = model.predict(source=image, conf=confidence, verbose=False)[0]
                # Ultralytics plot() returns a BGR array; Streamlit displays RGB.
                annotated_rgb = result.plot()[..., ::-1]
                st.subheader("Detections")
                st.image(annotated_rgb, caption="Boxes show class name and confidence", use_container_width=True)
                if result.boxes is None or len(result.boxes) == 0:
                    st.info("No objects found above this confidence threshold. Try lowering it.")
                else:
                    rows = []
                    for box in result.boxes:
                        class_id = int(box.cls.item())
                        rows.append({
                            "Class": model.names[class_id],
                            "Confidence": round(float(box.conf.item()), 3),
                        })
                    st.dataframe(rows, hide_index=True, use_container_width=True)
                    st.caption(f"Found {len(rows)} object(s). Lower the confidence slider to include less certain detections.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

