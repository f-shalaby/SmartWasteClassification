# Smart Waste Classification Using YOLOv8

## Project Overview
Smart Waste Classification is a Computer Vision project that uses YOLOv8 to detect and classify recyclable waste into four categories:

- Glass
- Metal
- Paper
- Plastic

The project provides a simple web interface built with Streamlit. Users can upload an image, and the trained model detects waste objects, draws bounding boxes, and displays the predicted class and confidence score.

## Technologies Used
- Python 3.12
- YOLOv8 (Ultralytics)
- PyTorch
- OpenCV
- Streamlit
- NumPy
- Pillow (PIL)
- Roboflow Universe Dataset

## Dataset
The original dataset was obtained from Roboflow Universe.

Dataset Version: 10

Original dataset:
- 2,640 images
- 6 classes

After preprocessing and filtering, the dataset contains:

- 2,013 images
- 2,033 annotated objects
- 4 classes: Glass, Metal, Paper, Plastic

Dataset split after preprocessing:

| Split | Images |
|---|---:|
| Training | 1,611 |
| Validation | 196 |
| Testing | 206 |

## Model Training
The project uses YOLOv8n, a lightweight pretrained object detection model.

The model was fine-tuned using our prepared waste dataset.

Training configuration:
- Epochs: 50
- Image size: 416 × 416
- Batch size: 4
- Device: NVIDIA GPU (CUDA)

## Test Results
The model was evaluated on the held-out test set.

| Metric | Score |
|---|---:|
| Precision | 92.7% |
| Recall | 85.4% |
| mAP@50 | 93.8% |
| mAP@50-95 | 89.9% |

These results represent performance on the test split from the same dataset source.

## Web Application
The Streamlit application allows users to:

1. Upload a waste image.
2. Adjust the confidence threshold.
3. Detect and classify waste objects.
4. View bounding boxes and confidence scores.
5. View the total number of detected objects.
6. View detections grouped by category.

## Project Structure

```text
SmartWasteClassification/
│
├── app.py
├── prepare_dataset.py
├── yolov8n.pt
├── README.md
│
├── dataset/
│   ├── original/
│   └── four_classes/
│
└── runs/
    └── detect/
        └── runs/
            └── waste/
                └── yolov8n_waste/
                    └── weights/
                        └── best.pt
