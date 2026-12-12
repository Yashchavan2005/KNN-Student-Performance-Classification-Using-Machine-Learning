# ============================================================
# PROJECT NAME : KNN Student Performance Classification
#                Using Machine Learning
#
# AUTHOR NAME  : Yash Kumar Chavan
# DATE         : 12-12-2026
#
# ALGORITHM    : K-Nearest Neighbors (KNN)
# PROJECT TYPE : Supervised Machine Learning - Classification
# ============================================================


# Import Required Libraries

import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.neighbors import KNeighborsClassifier

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


Border = "-" * 50


# ============================================================
# STEP 01 : LOAD THE DATASET
# ============================================================

print(Border)
print("STEP 01 : LOAD THE DATASET")
print(Border)

# Dataset File Path
Datapath = "knn_student_performance.csv"

# Load Dataset Using Pandas
df = pd.read_csv(Datapath)

print("Dataset Loaded Successfully")

# Display First Five Records
print("\nFirst Five Entries:")
print(df.head())

# Display Last Five Records
print("\nLast Five Entries:")
print(df.tail())


# ============================================================
# STEP 02 : DATA ANALYSIS (EDA)
# ============================================================

print(Border)
print("STEP 02 : DATA ANALYSIS (EDA)")
print(Border)

# Display Dataset Shape
print("\nShape Of Dataset:")
print(df.shape)

# Display Column Names
print("\nColumn Names:")
print(df.columns)

# Check Missing Values
print("\nMissing Values Per Column:")
print(df.isnull().sum())

# Display Class Distribution
print("\nClass Distribution:")
print(df["result"].value_counts())

# Generate Statistical Report
print("\nStatistical Report:")
print(df.describe())

print("\nEnd Of Data Analysis")


# ============================================================
# STEP 03 : INDEPENDENT AND DEPENDENT VARIABLES
# ============================================================

print(Border)
print("STEP 03 : INDEPENDENT AND DEPENDENT VARIABLES")
print(Border)

# X = Independent Variables (Input Features)
# Y = Dependent Variable (Target Output)

# Remove Target Column From Dataset
X = df.drop(["result"], axis=1)

# Store Target Column
Y = df["result"]

print("\nIndependent Variable Shape:")
print(X.shape)

print("\nDependent Variable Shape:")
print(Y.shape)

print("\nIndependent And Dependent Variables Created Successfully")


# ============================================================
# STEP 04 : DATA VISUALIZATION
# ============================================================

print(Border)
print("STEP 04 : DATA VISUALIZATION")
print(Border)

# Create Figure
plt.figure(figsize=(7, 5))

# Create Scatter Plot
sns.scatterplot(
    data=df,
    x="study_hours",
    y="attendance_percent",
    hue="result"
)

# Add Graph Title
plt.title("Student Performance Dataset")

# Add X-Axis Label
plt.xlabel("Study Hours")

# Add Y-Axis Label
plt.ylabel("Attendance Percentage")

# Display Legend And Grid
plt.legend()
plt.grid()

# Display Graph
plt.show()


# ============================================================
# STEP 05 : TRAIN-TEST SPLIT
# ============================================================

print(Border)
print("STEP 05 : TRAIN-TEST SPLIT")
print(Border)

# Split Dataset Into Training And Testing Data
# 80% Training Data
# 20% Testing Data

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

# Display Training And Testing Shapes
print("\nX_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)

print("Y_train Shape:", Y_train.shape)
print("Y_test Shape:", Y_test.shape)

print("\nTrain-Test Split Completed Successfully")


# ============================================================
# STEP 06 : FEATURE SCALING
# ============================================================

print(Border)
print("STEP 06 : FEATURE SCALING")
print(Border)

# Create StandardScaler Object
scaler = StandardScaler()

# Fit And Transform Training Data
X_train = scaler.fit_transform(X_train)

# Transform Testing Data Using Training Data Scaling
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed Successfully")


# ============================================================
# STEP 07 : MODEL TRAINING
# ============================================================

print(Border)
print("STEP 07 : MODEL TRAINING")
print(Border)

# Create KNN Classifier Model
# n_neighbors=5 Means Consider 5 Nearest Neighbors

model = KNeighborsClassifier(n_neighbors=5)

# Train Model Using Training Data
model.fit(X_train, Y_train)

print("\nKNN Model Training Completed Successfully")


# ============================================================
# STEP 08 : MODEL PREDICTION
# ============================================================

print(Border)
print("STEP 08 : MODEL PREDICTION")
print(Border)

# Predict Results Using Testing Data
Y_pred = model.predict(X_test)

# Display Actual Values
print("\nActual Values:")
print(Y_test.values)

# Display Predicted Values
print("\nPredicted Values:")
print(Y_pred)

print("\nModel Prediction Completed Successfully")


# ============================================================
# STEP 09 : MODEL EVALUATION
# ============================================================

print(Border)
print("STEP 09 : MODEL EVALUATION")
print(Border)

# Calculate Accuracy Score
accuracy = accuracy_score(Y_test, Y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


# Classification Report
# Precision, Recall, F1-Score And Support

print("\nClassification Report:")

print(classification_report(Y_test, Y_pred))


# ============================================================
# STEP 10 : CONFUSION MATRIX
# ============================================================

print(Border)
print("STEP 10 : CONFUSION MATRIX")
print(Border)

# Calculate Confusion Matrix
cm = confusion_matrix(Y_test, Y_pred)

# Display Confusion Matrix
print("\nConfusion Matrix:")
print(cm)


# ============================================================
# STEP 11 : CONFUSION MATRIX VISUALIZATION
# ============================================================

print(Border)
print("STEP 11 : CONFUSION MATRIX VISUALIZATION")
print(Border)

# Create Heatmap
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

# Add Graph Title
plt.title("KNN Confusion Matrix")

# Add Axis Labels
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

# Display Graph
plt.show()


# ============================================================
# PROJECT EXECUTION COMPLETED
# ============================================================

print(Border)
print("KNN STUDENT PERFORMANCE CLASSIFICATION")
print("PROJECT EXECUTION COMPLETED SUCCESSFULLY")
print(Border)
