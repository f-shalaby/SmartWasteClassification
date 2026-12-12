
from pathlib import Path

import cv2
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO


# ==========================================
# 1. Application Configuration
# ==========================================

st.set_page_config(
    page_title="Smart Waste Classification",
    page_icon="♻️",
    layout="wide"
)

st.title("♻️ Smart Waste Classification")

st.write(
    "Upload an image and let our AI model detect "
    "and classify recyclable waste."
)


# ==========================================
# 2. Model Configuration
# ==========================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "runs"
    / "detect"
    / "runs"
    / "waste"
    / "yolov8n_waste"
    / "weights"
    / "best.pt"
)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


# ==========================================
# 3. Sidebar Settings
# ==========================================

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=0.95,
    value=0.5,
    step=0.05
)

st.sidebar.write(
    "Adjust the confidence threshold "
    "to control detection sensitivity."
)


# ==========================================
# 4. Image Upload
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 5. Run Object Detection
# ==========================================

if uploaded_file is not None:

    image_column, result_column = st.columns(2)

    with image_column:

        st.subheader("Original Image")

        st.image(
            uploaded_file,
            width="stretch"
        )

    if st.button("🔍 Detect Waste", type="primary"):

        try:

            with st.spinner("Analyzing image..."):

                # Load the trained YOLO model
                model = load_model()

                # Read uploaded image
                image = Image.open(
                    uploaded_file
                ).convert("RGB")

                # Select GPU if available
                device = (
                    0 if torch.cuda.is_available()
                    else "cpu"
                )

                # Run YOLO prediction
                results = model.predict(
                    source=image,
                    conf=confidence,
                    imgsz=416,
                    device=device,
                    verbose=False
                )

                result = results[0]

                # Draw bounding boxes
                annotated_image = result.plot()

                # Convert BGR to RGB
                annotated_image = cv2.cvtColor(
                    annotated_image,
                    cv2.COLOR_BGR2RGB
                )

            with result_column:

                st.subheader("Detection Results")

                st.image(
                    annotated_image,
                    width="stretch"
                )

            # ==================================
            # 6. Display Detection Statistics
            # ==================================

            st.divider()

            st.subheader("Detection Summary")

            if (
                result.boxes is not None
                and len(result.boxes) > 0
            ):

                class_counts = {}
                detections = []

                for box in result.boxes:

                    class_id = int(box.cls.item())

                    class_name = result.names[class_id]

                    confidence_score = float(
                        box.conf.item()
                    )

                    class_counts[class_name] = (
                        class_counts.get(class_name, 0) + 1
                    )

                    detections.append({
                        "Class": class_name.capitalize(),
                        "Confidence": (
                            f"{confidence_score:.2%}"
                        )
                    })

                # Total detected objects
                total_objects = len(detections)

                st.metric(
                    "Total Objects Detected",
                    total_objects
                )

                # Count objects by category
                st.write("### Objects by Category")

                columns = st.columns(4)

                waste_classes = [
                    "glass",
                    "metal",
                    "paper",
                    "plastic"
                ]

                for index, class_name in enumerate(
                    waste_classes
                ):

                    with columns[index]:

                        st.metric(
                            class_name.capitalize(),
                            class_counts.get(class_name, 0)
                        )

                # Display individual detections
                st.write("### Individual Detections")

                st.table(detections)

            else:

                st.warning(
                    "No waste objects detected. "
                    "Try lowering the confidence threshold."
                )

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )
