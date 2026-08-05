import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

BASE_DIR = "C:/Users/nehak/OneDrive/文档/TASK -3"
TRAIN_DIR = BASE_DIR + "/training_set/training_set"
TEST_DIR = BASE_DIR + "/test_set/test_set"
IMG_SIZE = 96
SAMPLE_LIMIT_PER_CLASS = 2000

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    stream = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(stream, flags)
    return img

def load_data(base_dir, sample_limit):
    images = []
    labels = []

    cat_dir = os.path.join(base_dir, "cats")
    dog_dir = os.path.join(base_dir, "dogs")

    cat_files = [f for f in os.listdir(cat_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))][:sample_limit]
    dog_files = [f for f in os.listdir(dog_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))][:sample_limit]

    for file in cat_files:
        img = imread_unicode(os.path.join(cat_dir, file), cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(0)

    for file in dog_files:
        img = imread_unicode(os.path.join(dog_dir, file), cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(1)

    return images, labels

def extract_hog(img_gray):
    return hog(img_gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")

def extract_color_histogram(img_color, bins=32):
    hist_features = []
    for i in range(3):
        hist = cv2.calcHist([img_color], [i], None, [bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        hist_features.extend(hist)
    return np.array(hist_features)

def extract_combined_features(images):
    features = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hog_feat = extract_hog(gray)
        color_feat = extract_color_histogram(img)
        combined = np.concatenate([hog_feat, color_feat])
        features.append(combined)
    return np.array(features)

def predict_single_image(img_path, model, scaler):
    img = imread_unicode(img_path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_feat = extract_hog(gray)
    color_feat = extract_color_histogram(img)
    feature = np.concatenate([hog_feat, color_feat]).reshape(1, -1)
    feature = scaler.transform(feature)
    prediction = model.predict(feature)[0]
    label = "Dog" if prediction == 1 else "Cat"

    display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(display_img)
    plt.title(f"Predicted: {label}")
    plt.axis("off")
    plt.show()

    return label

X_train_imgs, y_train = load_data(TRAIN_DIR, SAMPLE_LIMIT_PER_CLASS)
X_test_imgs, y_test = load_data(TEST_DIR, SAMPLE_LIMIT_PER_CLASS)

print("Loaded train images:", len(X_train_imgs))
print("Loaded test images:", len(X_test_imgs))

X_train = extract_combined_features(X_train_imgs)
X_test = extract_combined_features(X_test_imgs)
y_train = np.array(y_train)
y_test = np.array(y_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

param_grid = {
    "C": [1, 10, 50],
    "gamma": ["scale", 0.01, 0.001],
    "kernel": ["rbf"]
}

grid = GridSearchCV(SVC(), param_grid, cv=3, n_jobs=-1, verbose=2)
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
model = grid.best_estimator_

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["Cat", "Dog"])
plt.yticks([0, 1], ["Cat", "Dog"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.colorbar()
plt.show()

TEST_IMAGE_PATH = os.path.join(TEST_DIR, "cats", os.listdir(os.path.join(TEST_DIR, "cats"))[0])
result = predict_single_image(TEST_IMAGE_PATH, model, scaler)
print("Prediction:", result)