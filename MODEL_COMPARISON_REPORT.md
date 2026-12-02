# MODEL COMPARISON REPORT
## Aerial Object Classification and Detection

**Project By:** Pratik Singha Roy  
**Domain:** Artificial Intelligence and Machine Learning  
**Programming Language:** Python

---

## 1. Introduction

This project focuses on aerial image classification and object detection to distinguish between Birds and Drones.

Three deep learning classification models were implemented and evaluated:
- Custom Convolutional Neural Network (CNN)
- MobileNetV2
- Fine-Tuned MobileNetV2

YOLOv8 was additionally trained for object detection.

The objective was to compare classification performance and evaluate object detection using standard performance metrics.

## 2. Dataset Description

The classification dataset contains two classes:

- Bird
- Drone

### Dataset Split

| Dataset | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1414 | 1248 | 2662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1752** | **1567** | **3319** |

Input image size: 224 × 224 pixels.

## 3. Classification Models

### 3.1 Custom CNN

A custom Convolutional Neural Network was developed for binary image classification.

It learns image features through convolution and pooling operations and uses dense layers for final classification.

**Test Accuracy: 74.88%**

### 3.2 MobileNetV2

MobileNetV2 is a lightweight pretrained convolutional neural network based on transfer learning.

It was used to extract meaningful image features and classify aerial images into Bird and Drone categories.

**Test Accuracy: 97.67%**

### 3.3 Fine-Tuned MobileNetV2

The MobileNetV2 model was further fine-tuned to adapt its pretrained features to the aerial image dataset.

**Test Accuracy: 97.67%**

**Test Loss: 0.0477**

## 4. Classification Performance Comparison

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 74.88% |
| MobileNetV2 | 97.67% |
| Fine-Tuned MobileNetV2 | 97.67% |

### Performance Analysis

MobileNetV2 achieved significantly higher test accuracy than the custom CNN.

Fine-tuned MobileNetV2 achieved the same test accuracy as the original MobileNetV2 model.

Therefore, fine-tuning did not produce an additional accuracy improvement on the reported test results.

## 5. YOLOv8 Object Detection

YOLOv8 was trained separately for Bird and Drone object detection.

The model was trained for 15 epochs.

### Detection Results

| Metric | Result |
|---|---:|
| Precision | 84.88% |
| Recall | 76.76% |
| mAP@50 | 81.13% |
| mAP@50-95 | 53.16% |

### Class-wise Performance

| Class | Precision | Recall | mAP@50 |
|---|---:|---:|---:|
| Bird | 81.9% | 65.0% | 72.8% |
| Drone | 87.8% | 88.5% | 89.4% |

The results indicate that YOLOv8 achieved stronger detection performance for Drone objects than Bird objects in the evaluated dataset.

## 6. Classification vs Object Detection

Classification and object detection perform different tasks.

- Classification predicts the category of an input image.
- Object detection identifies objects and their locations using bounding boxes.

MobileNetV2 models were evaluated using classification accuracy, while YOLOv8 was evaluated using precision, recall and mean Average Precision.

These metrics should not be directly compared as equivalent measurements.

## 7. Conclusion

The experimental results show that transfer learning with MobileNetV2 achieved better classification accuracy than the custom CNN.

Both MobileNetV2 and Fine-Tuned MobileNetV2 achieved 97.67% test accuracy.

YOLOv8 successfully performed aerial object detection with an overall mAP@50 of 81.13%.

The project demonstrates the application of deep learning, transfer learning and object detection techniques for Bird and Drone classification and detection.

## 8. Future Improvements

- Increase and diversify the training dataset.
- Improve Bird detection recall.
- Experiment with additional pretrained architectures.
- Perform hyperparameter optimization.
- Evaluate models on more diverse real-world aerial images.

---

**Project:** Aerial Object Classification and Detection  
**Author:** Pratik Singha Roy
---

## 9. Model Performance Visualizations

### 9.1 Custom CNN Performance

**Training and Validation Accuracy**

![Custom CNN Accuracy](outputs/Custom_CNN_accuracy.png)

**Training and Validation Loss**

![Custom CNN Loss](outputs/Custom_CNN_loss.png)

**Confusion Matrix**

![Custom CNN Confusion Matrix](outputs/Custom_CNN_confusion_matrix.png)

### 9.2 MobileNetV2 Performance

**Training and Validation Accuracy**

![MobileNetV2 Accuracy](outputs/MobileNetV2_accuracy.png)

**Training and Validation Loss**

![MobileNetV2 Loss](outputs/MobileNetV2_loss.png)

**Confusion Matrix**

![MobileNetV2 Confusion Matrix](outputs/MobileNetV2_confusion_matrix.png)

### 9.3 YOLOv8 Object Detection Performance

**Training Results**

![YOLOv8 Results](outputs/yolo/aerial_detection/results.png)

**Precision-Recall Curve**

![YOLOv8 PR Curve](outputs/yolo/test_evaluation/BoxPR_curve.png)

**F1 Score Curve**

![YOLOv8 F1 Curve](outputs/yolo/test_evaluation/BoxF1_curve.png)

**YOLOv8 Confusion Matrix**

![YOLOv8 Confusion Matrix](outputs/yolo/test_evaluation/confusion_matrix.png)

**Normalized Confusion Matrix**

![YOLOv8 Normalized Confusion Matrix](outputs/yolo/test_evaluation/confusion_matrix_normalized.png)