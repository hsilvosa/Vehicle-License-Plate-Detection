# Vehicle License Plate Detection using Supervised Machine Learning

This repository contains the implementation and evaluation of a binary classification system for vehicle license plate detection. The project was completed as part of the Machine Learning I (Aprendizaje Automático I) course for the Degree in Data Science and Engineering (GCEID) at the University of A Coruña.

---

## Project Objectives

1. **Patch Classification**: Train supervised machine learning models to classify whether a given image patch is a vehicle license plate (positive class) or not (negative class).
2. **License Plate Detection**: Use a sliding window search combined with the trained models to locate the license plates in full, realistic test images.

---

## Directory Structure

```text
├── data/
│   ├── positivos/      # 99 PNG image patches containing license plates
│   ├── negativos/      # 253 PNG image patches of non-license plates (backgrounds, car parts)
│   ├── test/           # 3 full PNG images for sliding window verification
│   └── dataset.txt     # Pre-extracted 11 features and class labels for training
├── docs/
│   └── report.pdf      # Detailed Spanish project report (originally Grupo-13B.pdf)
├── models/
│   ├── modelo_final.jls # The final chosen model (Decision Tree of depth 8)
│   └── checkpoints/    # 13 pre-trained serialized model variations (.jls files)
├── src/
│   ├── main.jl         # Main execution script for model comparison and sliding window search
│   ├── models.jl       # Implementation of validation metrics, ANN training, and CV wrappers
│   └── utils.jl        # Image utilities, dataset loading, and feature extraction functions
└── .gitignore          # Ignores local dataset PNG files
```

---

## Feature Extraction

Each image patch is converted to grayscale and color matrices to extract **11 distinct features**:

### Grayscale Features (2)
* **Mean Grayscale Intensity**: The average brightness across the patch.
* **Standard Deviation of Grayscale**: The intensity variation across pixels.

### Morphological Features (3)
The grayscale patch is converted to a binary matrix using a threshold of `0.85 * mean_intensity`. The `ImageMorphology.label_components` function is used to identify connected pixel components:
* **Mean Width**: The average normalized width occupied by each connected component.
* **Mean Height**: The average normalized height occupied by each connected component.
* **Component Count**: The total number of detected connected components (objects) in the patch.

### Color Features (6)
* **Mean and Standard Deviation of Red channel**
* **Mean and Standard Deviation of Green channel**
* **Mean and Standard Deviation of Blue channel**

---

## Machine Learning Models

Four families of supervised machine learning algorithms were evaluated using **10-fold cross-validation**:

1. **Artificial Neural Networks (ANN)**
   * Built and trained with the `Flux.jl` library.
   * Topologies evaluated (hidden layer neurons): `[10, 4]`, `[5, 3]`, `[1, 1]`, `[2, 1]`.
   * Optimization: Binary cross-entropy loss, ADAM optimizer (learning rate = 0.01), early stopping on a 10% validation set (up to 6 epochs without loss reduction).
2. **Support Vector Machines (SVM)**
   * Implemented using `ScikitLearn.jl`.
   * Kernels compared: Radial Basis Function (RBF) (with C=1, degree=3, gamma=2) and Linear kernel.
3. **Decision Trees (DT)**
   * Implemented using `ScikitLearn.jl`.
   * Max depths compared: 2, 8, and 16.
4. **k-Nearest Neighbors (kNN)**
   * Implemented using `ScikitLearn.jl`.
   * Neighborhood sizes compared (k): 3, 6, and 9.

---

## Evaluation Metrics

To account for class imbalance (99 positives vs. 253 negatives), weighted averages were computed for the following metrics:
* **Accuracy** and **Error Rate**
* **Sensitivity (Recall)** and **Specificity**
* **Positive Predictive Value (PPV / Precision)** and **Negative Predictive Value (NPV)**
* **F1-Score**
* **Confusion Matrices**

---

## Findings and Performance Results

### Model Cross-Validation
* **SVM (RBF kernel)**, **Decision Trees (depth 8 & 16)**, and **kNN (k=3)** performed exceptionally well on the training partition, achieving F1-scores and accuracies above 90-95%.
* **Decision Trees** of depth 8 and 16 exhibited "perfect" metrics on the training set, suggesting potential overfitting to the training distribution.
* **Artificial Neural Networks (ANNs)** performed the poorest, showing higher variance and lower overall metrics compared to the other approaches.

### Sliding Window Test (`test/` images)
The **Decision Tree of depth 8** was selected as the final model (`models/modelo_final.jls`) to detect license plates in three full test images using a sliding window search (windows of 150x50 and 120x40):
* **Successes**: The model successfully identified and drew red bounding boxes around the actual license plate in all three test images.
* **Limitations**: It generated a high number of false positives on background components (e.g., sidewalks, building facades, and car windows). This is because shadows, textures, and tile alignments generated binary morphological shapes and color profiles that matched the features of license plates.
* **Other Models**: The SVM and kNN models produced significantly worse results in the sliding window test, leading to massive amounts of false positives across the images.

### Conclusions and Future Work
* The extracted 11 color and morphological features are highly effective for classifying isolated license plate patches but lack the robustness required for complex, full-scene object detection.
* **Future Work**:
  * Utilize **Convolutional Neural Networks (CNNs)** (such as YOLO or Faster R-CNN) which automatically extract spatial hierarchical features and are robust to lighting/noise.
  * Extract more robust visual features (e.g., Histograms of Oriented Gradients (HOG), Sobel edges, or Gabor filters).
  * Expand the training dataset with more varied illumination, backgrounds, and angles.

---

## How to Run

### Prerequisites
Make sure you have Julia installed along with the required packages:
* `Images`
* `JLD2`
* `Statistics`
* `DelimitedFiles`
* `Serialization`
* `Flux`
* `ScikitLearn`

### Execution
Run the main script from the root directory of the project:
```bash
julia src/main.jl
```
This script will:
1. Load the features from `data/dataset.txt`.
2. Normalize inputs and perform 10-fold cross-validation for ANN, SVM, Decision Tree, and kNN models.
3. Deserialize the final model (`models/modelo_final.jls`).
4. (Optional) Run the sliding window search on the test images (uncomment the search block at the end of `src/main.jl` to execute).
