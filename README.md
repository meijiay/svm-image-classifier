# SVM Image Classifier
A binary image classification project built with Python and scikit-learn. The model uses a Support Vector Machine (SVM) with an RBF kernel to classify unseen image data after feature normalization.

## About
This project was completed as part of Introduction to AI (CAI 4002) course. The objective was to train an SVM classifier, evaluate it on unseen data, and generate predictions that satisfied the assignment's accuracy and formatting requirements.

## Features
- Trains a Support Vector Machine (SVM) classifier
- Uses feature normalization with StandardScaler
- Implements an RBF kernel for non-linear classification
- Predicts labels for unseen test data
- Outputs predictions in the required format for evaluation

## Technologies
- Python
- NumPy
- scikit-learn
- StandardScaler
- Support Vector Machine (SVM)

## Data Files
This project requires the following NumPy data files:

- `data_train.npy`
- `label_train.npy`
- `data_test.npy`

Place these files in the project directory before running the program.

> **Note:** The dataset is not included in this repository.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running

```bash
python project4.py
```

The program trains the model using the training dataset and outputs predictions for the test dataset.
