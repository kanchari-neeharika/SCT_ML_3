# SCT_ML_3 — Cats vs Dogs Classification using SVM

## Task
Implement a Support Vector Machine (SVM) to classify images of cats and dogs from the Kaggle dataset.
This project is part of the **SkillCraft Technology (SCT)** internship — Machine Learning Track, Task 3.

## Dataset
[Cat and Dog Dataset](https://www.kaggle.com/datasets/tongpython/cat-and-dog) (Kaggle)

The dataset is organized as:
```
training_set/
    cats/
    dogs/
test_set/
    cats/
    dogs/
```

## Approach
1. Loaded grayscale/color images from the training and test directories, resizing each to a fixed size (96x96).
2. Extracted **HOG (Histogram of Oriented Gradients)** features to capture shape and edge structure.
3. Extracted **color histogram** features (per BGR channel) to capture color distribution patterns.
4. Combined both feature sets into a single feature vector per image and standardized them with `StandardScaler`.
5. Tuned SVM hyperparameters (`C`, `gamma`, `kernel`) using **GridSearchCV** with 3-fold cross-validation.
6. Trained the final SVM (RBF kernel) on the best parameters found.
7. Evaluated the model on the held-out test set and visualized results with a confusion matrix.
8. Tested the trained model on a single new image for prediction.

## Results

### Best Hyperparameters
```
C = 10
gamma = 'scale'
kernel = 'rbf'
```

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Cat | 0.73 | 0.75 | 0.74 | 1011 |
| Dog | 0.74 | 0.72 | 0.73 | 1012 |

**Overall Accuracy: ~73%**

### Confusion Matrix
<img width="456" height="391" alt="confusion matrix" src="https://github.com/user-attachments/assets/ad152a11-8e29-4e31-9a81-71034d939e06" />


### Sample Prediction
<img width="463" height="409" alt="cat" src="https://github.com/user-attachments/assets/41fce371-7077-4db0-b5e8-bc6d61e63941" />


## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/kanchari-neeharika/SCT_ML_3.git
   cd SCT_ML_3
   ```
2. Install dependencies:
   ```bash
   pip install opencv-python numpy scikit-learn scikit-image matplotlib
   ```
3. Download the dataset from Kaggle (link above) and update the `BASE_DIR` path in the script to point to your local dataset folder.
4. Run the script:
   ```bash
   python svm_cats_vs_dogs.py
   ```
5. The script will print training/test set sizes, best hyperparameters, accuracy, and a classification report, then display a confusion matrix and a sample prediction.

## Tech Stack
- Python
- OpenCV
- NumPy
- Scikit-learn (SVM, GridSearchCV, StandardScaler)
- Scikit-image (HOG)
- Matplotlib

## Notes
- Classical feature-based methods (HOG + color histograms + SVM) typically plateau around 70-80% accuracy on this dataset. A convolutional neural network (CNN) would likely achieve higher accuracy but was intentionally avoided here to demonstrate a traditional machine learning pipeline.
- On Windows systems with non-ASCII characters in file paths, images are read via `np.fromfile` + `cv2.imdecode` instead of `cv2.imread` to avoid path-decoding issues.

## Author
Kanchari Neeharika

Made as part of the SkillCraft Technology ML Internship.
