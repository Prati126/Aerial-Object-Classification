@'
# Aerial Object Classification and Detection Using Deep Learning

<p align="center">
  <b>An AI-powered Computer Vision system for distinguishing Birds and Drones in aerial images.</b>
</p>

## 1. Project Overview

Aerial Object Classification and Detection is a Deep Learning and Computer Vision project designed to identify and distinguish birds from drones in aerial images.

The project combines image classification techniques with object detection to provide an intelligent solution for recognizing aerial objects. It uses a Custom Convolutional Neural Network (CNN), MobileNetV2 transfer learning, and YOLOv8 object detection.

A Streamlit-based web application provides an interactive interface where users can upload images, view classification predictions, examine confidence scores, and visualize detected objects with bounding boxes.

The primary objective is to explore and compare different deep learning approaches and develop a practical aerial object recognition application.

## 2. Project Objectives

- Classify aerial images into Bird and Drone categories.
- Develop a Custom CNN classification model.
- Apply transfer learning using MobileNetV2.
- Improve model training through fine-tuning.
- Implement YOLOv8 for object detection.
- Evaluate models using standard performance metrics.
- Develop an interactive Streamlit web application.
- Compare classification and detection performance.

## 3. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| MobileNetV2 | Transfer learning |
| Custom CNN | Image classification |
| YOLOv8 | Object detection |
| OpenCV | Image processing |
| Streamlit | Web application interface |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| Scikit-learn | Model evaluation |
| Pillow | Image handling |
| VS Code | Development environment |

## 4. Dataset Description

The project uses an aerial image dataset containing two object categories:

- Bird
- Drone

### Classification Dataset Distribution

| Dataset Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1414 | 1248 | 2662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| Total | 1752 | 1567 | 3319 |

The dataset is divided into training, validation, and testing subsets to support model training, validation, and independent performance evaluation.

### Image Preprocessing

The classification pipeline includes:
- Image resizing to 224 × 224 pixels.
- Pixel scaling through model preprocessing.
- Horizontal flipping.
- Random rotation.
- Random zoom augmentation.

## 5. Deep Learning Models

### 5.1 Custom Convolutional Neural Network (CNN)

A custom CNN architecture was developed to learn visual features from aerial images.

The model performs feature extraction through convolutional and pooling operations and uses fully connected layers for binary classification.

**Test Accuracy: 74.88%**

### 5.2 MobileNetV2 Transfer Learning

MobileNetV2 was used as a pre-trained feature extraction architecture.

Transfer learning allows the model to reuse previously learned visual features and adapt them to the Bird and Drone classification task.

**Test Accuracy: 97.67%**

### 5.3 Fine-Tuned MobileNetV2

The MobileNetV2 model was further fine-tuned to adapt its learned features to the project dataset.

The final layers were selectively unfrozen and trained with a low learning rate. Early stopping and learning-rate reduction techniques were used during training.

**Test Accuracy: 97.67%**

## 6. Classification Model Comparison

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 74.88% |
| MobileNetV2 | 97.67% |
| Fine-Tuned MobileNetV2 | 97.67% |

MobileNetV2 achieved the highest classification accuracy among the evaluated models. Fine-tuning retained the same test accuracy.

## 7. YOLOv8 Object Detection

YOLOv8 was implemented to detect and localize birds and drones in aerial images.

Unlike image classification, object detection identifies object locations and predicts bounding boxes around detected objects.

The model was trained for 15 epochs using the available object detection dataset.

### YOLOv8 Test Results

| Evaluation Metric | Result |
|---|---:|
| Precision | 84.88% |
| Recall | 76.76% |
| mAP@50 | 81.13% |
| mAP@50-95 | 53.16% |

### Class-wise Detection Performance

| Class | Precision | Recall | mAP@50 |
|---|---:|---:|---:|
| Bird | 81.9% | 65.0% | 72.8% |
| Drone | 87.8% | 88.5% | 89.4% |

The model demonstrates its ability to detect both object categories, with stronger detection performance for drones in the evaluated test set.

## 8. Model Evaluation

The project evaluates classification models using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

YOLOv8 is evaluated using:
- Precision
- Recall
- mAP@50
- mAP@50-95

Training and evaluation visualizations are saved in the outputs directory, including accuracy graphs, loss graphs, confusion matrices, and YOLO performance plots.

## 9. Streamlit Web Application

An interactive web application was developed using Streamlit.

### Application Features

1. Image Upload  
   Users can upload aerial images for analysis.

2. Image Classification  
   The application predicts whether the uploaded image contains a Bird or Drone.

3. Confidence Score  
   Displays the model's prediction confidence and class probabilities.

4. Object Detection  
   YOLOv8 detects objects and draws bounding boxes around them.

5. Combined Analysis  
   Users can run classification and object detection together.

6. Visual Results  
   The application displays the uploaded image and model predictions.

## 10. Project Structure

```text
Aerial_Object_Classification/
│
├── app.py
├── yolov8n.pt
│
├── dataset/
│   ├── classification_dataset/
│   └── object_detection_Dataset-.../
│
├── models/
│   ├── custom_cnn.keras
│   ├── mobilenetv2.keras
│   ├── mobilenetv2_finetuned.keras
│   └── best_yolov8.pt
│
├── outputs/
│   ├── Custom_CNN_accuracy.png
│   ├── Custom_CNN_loss.png
│   ├── Custom_CNN_confusion_matrix.png
│   ├── MobileNetV2_accuracy.png
│   ├── MobileNetV2_loss.png
│   ├── MobileNetV2_confusion_matrix.png
│   └── yolo/
│
├── src/
│   ├── check_dataset.py
│   ├── train_classification.py
│   ├── finetune_mobilenet.py
│   ├── train_yolo.py
│   └── test_bird_prediction.py
│
├── requirements.txt
└── README.md