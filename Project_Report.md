# Project Report: Machine Learning Evaluation on Caltech-256

## 1. Introduction

Image classification is the task of assigning an image to one of a set
of object categories. The performance of an image classification system
depends on both the way image information is represented and the
classifier used to learn from that information.

This project evaluates three traditional image feature
descriptors---Histogram of Oriented Gradients (HOG), Local Binary
Patterns (LBP), and Oriented FAST and Rotated BRIEF (ORB)---with three
machine learning classifiers: Support Vector Machine (SVM), Random
Forest, and Decision Tree. The experiments examine how performance
changes as the number of object classes increases.

A further experiment uses a pretrained ResNet50 model to extract deep
image features and an SVM to classify them.

## 2. Objectives

The main objectives were:

-   Prepare a balanced subset of the Caltech-256 dataset.
-   Extract image features using HOG, LBP, and ORB.
-   Evaluate SVM, Random Forest, and Decision Tree classifiers.
-   Compare performance at 5, 10, 20, 30, 40, 50, 60, and 70 classes.
-   Compare accuracy, Macro F1, and execution time.
-   Explore whether pretrained ResNet50 features improve classification
    performance.

## 3. Dataset and Selection

The project used the Caltech-256 dataset, which contains images
organized into object-category folders.

The notebook found 258 class folders and identified 137 classes
containing at least 100 images. From these eligible classes, 70 were
selected using a fixed random state of 42. The selected class names were
sorted and saved in `selected_caltech256_classes.csv`.

A maximum of 100 images was randomly selected from each chosen class
using `random.sample()`, with `random.seed(42)` set before selection.
All 7,000 selected images were successfully loaded.

The dataset was divided into training and testing sets using an 80/20
stratified split: - Training set: 5,600 images - Testing set: 1,400
images - Classes represented: 70 in both sets - Split setting:
`test_size=0.2`, `random_state=42`, `stratify=labels_array`

Stratification keeps the class proportions consistent between the
training and testing sets.

## 4. Image Feature Extraction

Before feature extraction, images were resized to a common size of 128 ×
128 pixels for the traditional descriptors. The feature extraction
methods represent images in different ways.

### 4.1 Histogram of Oriented Gradients (HOG)

HOG describes the distribution of edge directions and gradient
information in an image. The notebook converted each image to grayscale
and extracted HOG features using: - 9 orientation bins - 8 × 8 pixels
per cell - 2 × 2 cells per block - L2-Hys block normalization

Each image produced 8,100 features. The resulting training and testing
arrays had shapes `(5600, 8100)` and `(1400, 8100)`.

### 4.2 Local Binary Patterns (LBP)

LBP captures local texture by comparing each pixel with its neighboring
pixels and encoding the comparison pattern. The notebook used a uniform
LBP pattern with radius 3 and 24 sampling points. A 26-bin histogram was
calculated for each image.

The resulting training and testing arrays had shapes `(5600, 26)` and
`(1400, 26)`.

### 4.3 Oriented FAST and Rotated BRIEF (ORB)

ORB detects local keypoints and calculates a descriptor for each
detected point. The notebook resized images to 128 × 128, converted them
to grayscale, and used an ORB detector configured for up to 500
keypoints per image.

The training images produced 909,931 ORB descriptors in total.
MiniBatchKMeans was fitted on training descriptors only to create a
visual vocabulary of 100 words. Each image was then represented by a
normalized histogram of 100 visual words.

The resulting training and testing arrays had shapes `(5600, 100)` and
`(1400, 100)`. Fitting the vocabulary on training descriptors only
helped prevent information from the test set from entering this
feature-learning step.

## 5. Classification Models

Three classifiers were evaluated.

### 5.1 Support Vector Machine (SVM)

SVM learns a decision boundary to separate classes. The experiments used
an RBF kernel with `C=1.0` and `gamma="scale"`. Features were
standardized for SVM, with scaling values learned from the training data
and then applied to the test data.

### 5.2 Random Forest

Random Forest combines predictions from multiple decision trees. The
notebook used 100 trees, `random_state=42`, and parallel processing
through `n_jobs=-1`.

### 5.3 Decision Tree

Decision Tree learns a sequence of feature-based decisions to classify
images. The model used `random_state=42`.

## 6. Experimental Design

The traditional experiments tested eight class counts: 5, 10, 20, 30,
40, 50, 60, and 70.

For every class count, the notebook evaluated all three feature
descriptors with all three classifiers. This resulted in:

8 class counts × 3 descriptors × 3 classifiers = **72 experiments**

For each experiment, the notebook recorded: - Number of classes -
Feature descriptor - Classifier - Accuracy - Macro F1 - Number of
training images - Number of testing images - Execution time in seconds

The results were saved in `caltech256_experiment_results.csv`. Feature
arrays and labels were also saved in a compressed NPZ file so they could
be restored without repeating feature extraction.

## 7. Evaluation Metrics

**Accuracy** is the percentage of test images that the model classified
correctly.

**Macro F1** calculates the F1 score separately for each class and then
takes the unweighted average. Each class contributes equally to the
final score, regardless of the number of correct predictions.

**Execution time** records the time taken by the notebook for each model
training and prediction experiment. It provides a practical comparison
of computational cost in this environment.

## 8. Results and Analysis

### 8.1 Average Performance by Feature Descriptor

The average scores across the 72 traditional experiments were:

  Feature descriptor     Average accuracy   Average Macro F1
  -------------------- ------------------ ------------------
  HOG                              28.25%             27.79%
  LBP                              19.88%             18.41%
  ORB                              15.05%             14.03%

HOG achieved the highest average accuracy and Macro F1 among the three
descriptors. This indicates that gradient and edge-orientation
information was more useful than the texture and ORB visual-word
representations for these experiments.

### 8.2 Average Performance by Classifier

  Classifier        Average accuracy   Average Macro F1   Average time
  --------------- ------------------ ------------------ --------------
  SVM                         27.37%             25.85%      85.82 sec
  Random Forest               22.57%             21.25%       6.56 sec
  Decision Tree               13.25%             13.14%     140.84 sec

SVM achieved the highest average accuracy and Macro F1. Random Forest
had a much lower average execution time in this notebook. Decision Tree
had the lowest average classification scores and the highest recorded
average time. These times describe this particular execution environment
and experiment setup.

### 8.3 Effect of Increasing the Number of Classes

The notebook's accuracy line charts and heatmap compare all
classifier-descriptor combinations at each class count. Overall,
classification became more difficult as the number of classes increased.
The number of possible categories grew while the amount of training data
per class remained limited to 80 images.

The HOG + SVM combination was the strongest traditional approach in the
70-class experiment, with an accuracy of approximately 30.00% in the
original 72-experiment results. The later HOG SVM tuning experiment
reported 30.07% at `C=10`.

### 8.4 Best Traditional Results

The highest-accuracy result among the 72 traditional experiments was: -
Classes: 5 - Descriptor: HOG - Classifier: SVM - Accuracy: 69.00% -
Macro F1: 68.41%

This result was obtained with only five classes. Accuracy should
therefore be interpreted alongside the number of classes; it is not
directly equivalent to the result from a 70-class task.

### 8.5 HOG + SVM Parameter Tuning

The notebook tested different values of the SVM parameter `C` on the
70-class HOG features, using an RBF kernel and `gamma="scale"`.

    C value   Accuracy   Macro F1
  --------- ---------- ----------
        0.1     23.86%     23.95%
          1     30.00%     29.84%
         10     30.07%     29.73%
         50     30.07%     29.73%
        100     30.07%     29.73%

Increasing `C` from 0.1 to 1 improved accuracy considerably. Values
above 10 did not improve the recorded accuracy, which remained at
approximately 30.07%.

## 9. Additional Experiment: ResNet50 + SVM

After the traditional experiments, a further experiment was conducted
using a pretrained ResNet50 model.

ResNet50 is a deep convolutional neural network pretrained on ImageNet.
Its final classification layer was removed so that the network could be
used as a feature extractor. Images were resized to 224 × 224 pixels and
normalized using the ImageNet mean and standard deviation. The model
extracted a 2,048-dimensional feature vector for each of the 7,000
images.

Feature extraction was performed in batches of 32 on the CPU. The
extracted features were then divided into training and testing sets
using the reconstructed stratified split indices. An RBF SVM with `C=10`
and `gamma="scale"` was trained after standardizing the features.

The recorded results were:

  Metric       Result
  ---------- --------
  Accuracy     86.21%
  Macro F1     87.60%

These results are substantially higher than the approximately 30.07%
accuracy recorded for the 70-class HOG + SVM tuning experiment.

**Important comparison limitation:** the original traditional
experiments selected up to 100 images per class randomly using
`random.sample()`. After the kernel restart, the ResNet50 experiment
reconstructed the image paths using the first 100 sorted filenames in
each class folder. The reconstructed labels and stratified split label
sequences matched the saved labels, but this does not prove that the
exact same image files were used. Therefore, ResNet50 is reported as a
separate additional experiment, and the score difference should not be
presented as a controlled same-image improvement.

## 10. Conclusion

The 72 traditional experiments showed that the choice of feature
descriptor and classifier affected image classification performance. HOG
performed best on average among the traditional descriptors, while SVM
achieved the highest average accuracy and Macro F1 among the three
classifiers. The results also showed that classification generally
became more challenging as the number of classes increased.

The additional ResNet50 + SVM experiment achieved 86.21% accuracy and
87.60% Macro F1 on its reconstructed 70-class image set. This suggests
that pretrained deep features can be highly effective for this image
classification task. However, because the ResNet50 run did not use the
confirmed exact same selected image files as the original experiments, a
controlled comparison using identical image paths and split indices
would be needed to measure the improvement conclusively.

Overall, the project provided practical experience with image
preprocessing, traditional feature extraction, visual vocabularies,
machine learning classifiers, evaluation metrics, experiment tracking,
and pretrained deep feature extraction.
