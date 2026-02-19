## AI-Based Tigrigna Handwritten Character Recognition
# Overview

This project implements a Convolutional Neural Network (CNN) for recognizing Tigrigna handwritten characters. The system includes image preprocessing, character segmentation, line grouping, and Unicode text reconstruction.

The model is trained to classify 35 Tigrigna characters and reconstruct multi-line handwritten text.

# Features

Grayscale image preprocessing

Otsu thresholding and noise removal

Morphological operations for stroke enhancement

Character segmentation using contour detection

Line grouping and spatial gap-based space insertion

CNN-based character classification

Unicode text reconstruction

## Tech Stack

Python

TensorFlow / Keras

OpenCV

NumPy

Matplotlib

# Project Structure
├── appy.ipynb
├── main.ipynb
├── utils.py
├── model/
│   └── tigrigna_dataset_NEW.keras
├── sample-images/
│   └── image4.jpg
├── requirements.txt
└── README.md

# Model Details

Input size: 64x64 grayscale

Architecture: Convolutional Neural Network (CNN)

Loss function: Sparse Categorical Crossentropy

Optimizer: Adam

Output: 35 Tigrigna character classes

# Running Inference

**Install dependencies:**

pip install -r requirements.txt


**Ensure the trained model file exists inside:**

model/tigrigna_dataset_NEW.keras


Run the inference notebook or script to test predictions on sample handwritten images.

# Example Output

The system:

Segments characters line-by-line

Predicts each character

Inserts spaces based on bounding box gaps

Reconstructs full Tigrigna text

# Future Improvements

Deploy as REST API using FastAPI

Containerize using Docker

Add web-based interface for real-time inference

Improve segmentation robustness

## Author

Mihretab Yihdego
Computer Science and Engineering Graduate
Backend & AI Developer
