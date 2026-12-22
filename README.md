# Cats vs Dogs Classifier

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)

Compares four classical machine learning models on cat and dog photos, using the grayscale histogram as the only feature.

## Pipeline

1. Enhance the image: `blur`, `sharpen`, `brightness` or `none`, written pixel by pixel
2. Convert to grayscale and resize to 224 x 224
3. Build a 256-bin histogram
4. Train on 60% of the images and test on 40%
5. Print the confusion matrix, accuracy and classification report

**Models:** K-Nearest Neighbors, Decision Tree, Random Forest, SVM

## Run

The images are not included. Add your own in this layout:

```
data/
  cats_set/
  dogs_set/
```

```bash
pip install -r requirements.txt
python classify.py
```

Change `mode` in `classify.py` to compare enhancements. The enhancement loops are plain Python, so large images take time.
