# Caltech-256 Image Classification

## Overview

This project evaluates traditional image feature descriptors and machine
learning classifiers on the Caltech-256 image dataset. It studies how
classification performance changes as the number of object classes
increases.

## Dataset

-   Dataset: Caltech-256
-   Selected classes: 70 classes with at least 100 images available
-   Images used: 100 per class (7,000 total)
-   Train/test split: 80% training (5,600 images) and 20% testing (1,400
    images)
-   Split method: stratified, with `random_state=42`

The original experiments selected images randomly within each class
using `random.seed(42)`.

## Methods

**Feature descriptors** - **HOG:** captures image gradient and
edge-orientation information. - **LBP:** describes local texture
patterns. - **ORB:** detects local keypoints and descriptors, converted
into 100-bin visual-word histograms using MiniBatchKMeans.

**Classifiers** - Support Vector Machine (SVM) - Random Forest -
Decision Tree

The traditional experiment tested all combinations of 3 descriptors, 3
classifiers, and 8 class counts: 5, 10, 20, 30, 40, 50, 60, and 70. This
produced **72 experiments**.

An additional experiment used pretrained **ResNet50** to extract
2,048-dimensional deep features, followed by an RBF SVM.

## Main Results

Average accuracy across the 72 traditional experiments:

  Descriptor     Average accuracy
  ------------ ------------------
  HOG                      28.25%
  LBP                      19.88%
  ORB                      15.05%

Average accuracy by classifier:

  Classifier        Average accuracy
  --------------- ------------------
  SVM                         27.37%
  Random Forest               22.57%
  Decision Tree               13.25%

For the additional ResNet50 + SVM experiment: - Accuracy: **86.21%** -
Macro F1: **87.60%**

**Comparison note:** the ResNet50 experiment used a reconstructed image
set (the first 100 sorted image files per class), while the original
experiments used random sampling. It is therefore an additional result,
not a strictly same-image comparison.

## How to Run

1.  Install the required Python packages: `kagglehub`, `opencv-python`,
    `scikit-learn`, `scikit-image`, `matplotlib`, `seaborn`, `pandas`,
    `numpy`, `torch`, and `torchvision`.
2.  Open `Assignment.ipynb` in Jupyter Notebook.
3.  Run the notebook cells in order. KaggleHub downloads the dataset
    when needed.
4.  The notebook saves the selected class list and traditional
    experiment results as CSV files, and saves traditional feature
    arrays in an NPZ file.

ResNet50 uses pretrained ImageNet weights, which may need to be
downloaded on the first run.

## Evaluation

Accuracy measures the proportion of correctly classified test images.
Macro F1 calculates the F1 score for each class and averages the scores
equally, giving each class the same weight.
