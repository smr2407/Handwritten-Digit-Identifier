# Handwritten Digit Identifier

A machine learning project that classifies handwritten digits
using Decision Trees, Bagging and Boosting techniques.

## Live Website

[Launch Website](https://handwritten-digit-identifier-khyt.onrender.com)

## Project Report

[View PDF Report](./DLTask2/DLTask2%20final.pdf)

## Dataset

Scikit-learn Handwritten Digits Dataset
- 1,797 samples
- 64 features
- 10 classes (0–9)
- 80:20 training and testing split

## Model Comparison

| Model | Validation F1 | Test Accuracy |
|-------|---------------|---------------|
| Decision Tree | 84.54% | 82.50% |
| Bagging | 94.36% | 92.50% |
| AdaBoost | 96.20% | 96.39% |
| Random Forest | 97.27% | 96.11% |

## Selected Model

Random Forest was selected because it achieved the highest
mean macro F1 score during five-fold cross-validation.

## Features

- Run predictions on training and testing data
- Draw and classify handwritten digits
- View prediction probabilities
- Compare classification models
- Understand model selection and suitability

## Technology Stack

- Python
- Scikit-learn
- FastAPI
- HTML, CSS and JavaScript
- Render

## Author

Samar Nanda
