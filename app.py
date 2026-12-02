from pathlib import Path
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from ultralytics import YOLO

# ---------------------------------
# PROJECT PATHS
# ---------------------------------
ROOT = Path(__file__).resolve().parent

CLASSIFICATION_MODEL = ROOT / "models" / "mobilenetv2_finetuned.keras"
YOLO_MODEL = ROOT / "models" / "best_yolov8.pt"

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Bird", "Drone"]

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(
    page_title="Aerial Object Classification",
    page_icon="🛩️",
    layout="wide"
)

st.title("🛩️ Aerial Object Classification & Detection")
st.write(
    "AI-powered system to classify and detect "
    "Birds and Drones from aerial images."
)

st.divider()

# ---------------------------------
# LOAD MODELS
# ---------------------------------
@st.cache_resource
def load_classification_model():
    return tf.keras.models.load_model(
        CLASSIFICATION_MODEL,
        compile=False
    )

@st.cache_resource
def load_yolo_model():
    return YOLO(str(YOLO_MODEL))

# ---------------------------------
# CHECK MODEL FILES
# ---------------------------------
if not CLASSIFICATION_MODEL.exists():
    st.error("MobileNetV2 model not found!")
    st.stop()

if not YOLO_MODEL.exists():
    st.error("YOLOv8 model not found!")
    st.stop()

# ---------------------------------
# IMAGE UPLOAD
# ---------------------------------
uploaded_file = st.file_uploader(
    "Upload an aerial image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Input Image",
        width=450
    )

    st.divider()

    option = st.radio(
        "Select Prediction Mode",
        [
            "Classification",
            "Object Detection",
            "Both"
        ],
        horizontal=True
    )

    if st.button("Analyze Image", type="primary"):

        with st.spinner("AI models are analyzing the image..."):

            # Load models
            classification_model = load_classification_model()
            yolo_model = load_yolo_model()

            # ---------------------------------
            # CLASSIFICATION
            # ---------------------------------
            if option in ["Classification", "Both"]:

                resized = tf.image.resize(
                    np.array(image),
                    IMG_SIZE
                )

                input_image = tf.expand_dims(
                    resized,
                    axis=0
                )
                

                predictions = classification_model.predict(
                    input_image,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))
                confidence = float(predictions[predicted_index])

                predicted_class = CLASS_NAMES[predicted_index]

                st.subheader("🔍 Classification Result")

                st.success(
                    f"Prediction: {predicted_class}"
                )

                st.metric(
                    "Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.write("Class Probabilities")

                for i, class_name in enumerate(CLASS_NAMES):
                    st.progress(
                        float(predictions[i]),
                        text=f"{class_name}: {predictions[i] * 100:.2f}%"
                    )

            # ---------------------------------
            # YOLO OBJECT DETECTION
            # ---------------------------------
            if option in ["Object Detection", "Both"]:

                results = yolo_model.predict(
                    source=image,
                    conf=0.25,
                    imgsz=416,
                    verbose=False
                )

                result = results[0]

                detected_image = result.plot()

                # Convert BGR to RGB
                detected_image = detected_image[:, :, ::-1]

                st.subheader("🎯 YOLOv8 Detection Result")

                st.image(
                    detected_image,
                    caption="Detected Birds and Drones",
                    width=700
                )

                if len(result.boxes) > 0:

                    st.success(
                        f"{len(result.boxes)} object(s) detected!"
                    )

                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])

                        class_name = result.names[class_id]

                        st.write(
                            f"**{class_name}** — "
                            f"Confidence: {confidence * 100:.2f}%"
                        )

                else:
                    st.warning("No objects detected.")

st.divider()

st.caption(
    "Project: Aerial Object Classification & Detection | "
    "Models: MobileNetV2 + YOLOv8 Nano"
)