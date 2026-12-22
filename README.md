# Human Activity Classification using MobileNetV2

A deep learning-based Human Activity Classification system that identifies whether a person is **Standing** or **Walking** from images. The project uses MobileNetV2 with transfer learning and TensorFlow/Keras, with OpenCV for video-based activity prediction.

## Overview

Human Activity Classification is a computer vision project designed to recognize basic human activities from visual input.

The system classifies input images into two categories:

- **Standing**
- **Walking**

A pretrained MobileNetV2 model is used to extract image features and perform binary classification. OpenCV is integrated to process video frames and display activity predictions.

## Features

- Binary classification of Standing and Walking activities.
- Transfer learning using pretrained MobileNetV2.
- Image preprocessing and data augmentation.
- Model evaluation using accuracy, precision, recall, and F1-score.
- Confusion matrix visualization.
- Video frame processing and prediction using OpenCV.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow & Keras | Deep learning model development |
| MobileNetV2 | Pretrained feature extraction |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Matplotlib | Visualization of training results |
| Scikit-learn | Model evaluation |

## Dataset

The dataset was obtained from Roboflow and filtered to include images belonging to the two target activities.
Used a filtered dataset obtained from Roboflow: https://universe.roboflow.com/occupants-activity-detection/human-activities-detection-v2.

**Dataset Summary:**

| Split | Standing | Walking | Total |
|---|---:|---:|---:|
| Training | 80 | 80 | 160 |
| Validation | 20 | 20 | 40 |
| Testing | 20 | 20 | 40 |
| **Total** | **120** | **120** | **240** |

Only images containing one target activity were selected to maintain clear image-level labels.

### Preprocessing

- Resized images to 224 × 224 pixels.
- Applied MobileNetV2 preprocessing.
- Used data augmentation, including horizontal flipping, rotation, zoom, and brightness adjustment.
- Organized images into separate training, validation, and testing directories.

## Model Architecture

The project uses **MobileNetV2 with Transfer Learning**.

The pretrained ImageNet weights are used for feature extraction. The original classification head is replaced with:

1. Global Average Pooling layer
2. Dropout layer
3. Dense output layer with sigmoid activation

The model predicts the probability of an image belonging to the Walking class.

## Model Performance

The trained model was evaluated using the validation set, internal test set, and a small external image set.

| Evaluation | Accuracy |
|---|---:|
| Training | ~92% |
| Validation | ~85–87.5% |
| Internal Testing | 82.5% |
| External Testing | 80% |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Standing | 0.81 | 0.85 | 0.83 |
| Walking | 0.84 | 0.80 | 0.82 |

The model correctly classified 33 out of 40 images in the internal test set and 8 out of 10 images in the external test set.

## Video-Based Prediction

OpenCV is used to read video input, process individual frames, and pass them to the trained classification model.

The model generates an activity prediction for each processed frame.

Since the current approach classifies individual frames, it does not directly understand movement over time. This can cause inconsistent predictions when distinguishing between standing and walking.

## Repository Structure

```text
Human-Activity-Classification/
│
├── demo/                  # Video inference and demonstration
├── models/                # Trained model files
├── notebook/              # Model training and evaluation notebook
├── results/               # Evaluation results and visualizations
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
└── LICENSE                # License information
