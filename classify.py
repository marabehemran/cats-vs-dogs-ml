# Import required libraries
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn import svm 
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# ================= IMAGE ENHANCEMENT  =================
def apply_enhancement(img, mode):
    row = img.shape[0]
    col = img.shape[1]
    lay = img.shape[2]

    newImg = np.zeros((row, col, lay), dtype=np.uint8)

    # ================= BLUR =================
    if mode == "blur":
        for i in range(1, row-1):
            for j in range(1, col-1):
                for k in range(lay):
                    region = img[i-1:i+2, j-1:j+2, k]
                    newImg[i, j, k] = int(np.sum(region) / 9)

    # ================= SHARPEN =================
    elif mode == "sharpen":
        for i in range(1, row-1):
            for j in range(1, col-1):
                for k in range(lay):
                    center = img[i, j, k]
                    top = img[i-1, j, k]
                    bottom = img[i+1, j, k]
                    left = img[i, j-1, k]
                    right = img[i, j+1, k]

                    v = 5 * center - top - bottom - left - right

                    if v > 255:
                        v = 255
                    elif v < 0:
                        v = 0

                    newImg[i, j, k] = v

    # ================= BRIGHTNESS =================
    elif mode == "brightness":
        for i in range(row):
            for j in range(col):
                for k in range(lay):
                    current_pixel = img[i, j, k]
                    v = current_pixel + 50

                    if v > 255:
                        v = 255
                    elif v < 0:
                        v = 0

                    newImg[i, j, k] = v

    else:
        return img  

    return newImg


# Select enhancement mode
mode = "brightness"  
# "none" / "blur" / "sharpen" / "brightness"


# ================= HISTOGRAM =================

# Function to calculate histogram
def getHist(img):
    h,w=img.shape

    hist = np.zeros(256)

    for i in range(h):
        for j in range(w):

            c=img[i][j]
            hist[c]=hist[c]+1
    return hist

# Lists for dataset and labels
lbl=[]
dataset=[]

# Dataset path
path ="data"

# Read class folders
classes=os.listdir(path)

# Loop through classes
for i in classes:
    # Create class path
    classPath=os.path.join(path, i)
    # Read image names
    imgNameList=os.listdir(classPath)
    # Loop through images
    for j in imgNameList:

        # Create image path
        imgPath=os.path.join(classPath, j)
       
        # Read image
        img=cv2.imread(imgPath)
        
        # Apply enhancement
        img = apply_enhancement(img, mode)
        
        # Convert image to grayscale
        img=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Resize image
        img=cv2.resize(img,(224,224))
       
        # Extract histogram feature
        hist=getHist(img)

        # Store data and labels
        dataset.append(hist)
        lbl.append(i)

# Convert lists to numpy arrays
x = np.array(dataset)
y = np.array(lbl)

# Split dataset into training and testing
xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size=0.4, random_state=42)

# Create machine learning models
knnModel = KNeighborsClassifier(n_neighbors=3)
dtModel = DecisionTreeClassifier(max_depth=3)
rfModel = RandomForestClassifier(n_estimators=100)
svmModel = svm.SVC(kernel="rbf")

# Train models
knnModel.fit(xTrain, yTrain)
dtModel.fit(xTrain, yTrain)
rfModel.fit(xTrain, yTrain)
svmModel.fit(xTrain, yTrain)

# Predict test data
yPredictKNN = knnModel.predict(xTest)
yPredictDT = dtModel.predict(xTest)
yPredictRF = rfModel.predict(xTest)
yPredictSVM = svmModel.predict(xTest)


# Calculate confusion matrices
conMKNN=confusion_matrix(yTest, yPredictKNN)
conMDT=confusion_matrix(yTest, yPredictDT)
conMRF=confusion_matrix(yTest, yPredictRF)
conMSVM=confusion_matrix(yTest, yPredictSVM)

print("*************************************")

# Print confusion matrices
print("Confusion Matrix KNN")
print(conMKNN)
print("Confusion Matrix DT")
print(conMDT)
print("Confusion Matrix RF")
print(conMRF)
print("Confusion Matrix SVM")
print(conMSVM)

# Generate classification reports
reportKNN=classification_report(yTest, yPredictKNN)
reportDT=classification_report(yTest, yPredictDT)
reportRF=classification_report(yTest, yPredictRF)
reportSVM=classification_report(yTest, yPredictSVM)

# Calculate accuracy scores
accKNN=accuracy_score(yTest, yPredictKNN)
accDT=accuracy_score(yTest, yPredictDT)
accRF=accuracy_score(yTest, yPredictRF)
accSVM=accuracy_score(yTest, yPredictSVM)


# Print accuracy results
print("*************************************")

print("acc KNN",accKNN)
print("acc DT",accDT)
print("acc RF",accRF)
print("acc SVM",accSVM)

print("*************************************")

# Print classification reports
print("Report KNN")
print(reportKNN)
print("Report DT")
print(reportDT) 
print("Report RF")
print(reportRF) 
print("Report SVM")
print(reportSVM)