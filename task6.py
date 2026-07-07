# ==========================================
# Elevate Labs - Task 6
# K-Nearest Neighbors (KNN) Classification
# ==========================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

# ------------------------------------------
# Load Dataset
# ------------------------------------------

df = pd.read_csv("Iris.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# ------------------------------------------
# Remove ID Column
# ------------------------------------------

if "Id" in df.columns:
    df.drop("Id", axis=1, inplace=True)

# ------------------------------------------
# Separate Features and Target
# ------------------------------------------

X = df.drop("Species", axis=1)

y = df["Species"]

# ------------------------------------------
# Split Dataset
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------------------
# Normalize Features
# ------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ------------------------------------------
# Test Different Values of K
# ------------------------------------------

accuracy_list = []

print("\nAccuracy for Different K values:\n")

for k in range(1,16):

    model = KNeighborsClassifier(n_neighbors=k)

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    accuracy_list.append(accuracy)

    print(f"K = {k}  Accuracy = {accuracy:.4f}")

# ------------------------------------------
# Final Model (K = 5)
# ------------------------------------------

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

# ------------------------------------------
# Accuracy
# ------------------------------------------

print("\nFinal Model Accuracy:")

print(accuracy_score(y_test, y_pred))

# ------------------------------------------
# Confusion Matrix
# ------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")

print(cm)

ConfusionMatrixDisplay(confusion_matrix=cm).plot()

plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")

plt.show()

# ------------------------------------------
# Classification Report
# ------------------------------------------

print("\nClassification Report")

print(classification_report(y_test, y_pred))

# ------------------------------------------
# Accuracy vs K Graph
# ------------------------------------------

plt.figure(figsize=(8,5))

plt.plot(range(1,16), accuracy_list, marker="o")

plt.title("Accuracy vs K")

plt.xlabel("Number of Neighbors (K)")

plt.ylabel("Accuracy")

plt.grid(True)

plt.savefig("accuracy_vs_k.png")

plt.show()
# ==========================================
# Decision Boundary Visualization
# ==========================================

# Use only the first two features for visualization

X2 = df.iloc[:,0:2].values

y2 = df["Species"]

# Split Dataset

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2,
    y2,
    test_size=0.2,
    random_state=42
)

# Normalize

scaler2 = StandardScaler()

X2_train = scaler2.fit_transform(X2_train)

X2_test = scaler2.transform(X2_test)

# Train KNN

model2 = KNeighborsClassifier(n_neighbors=5)

model2.fit(X2_train, y2_train)

# Create Mesh Grid

x_min = X2_train[:,0].min() - 1
x_max = X2_train[:,0].max() + 1

y_min = X2_train[:,1].min() - 1
y_max = X2_train[:,1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

# Predict Grid

Z = model2.predict(np.c_[xx.ravel(), yy.ravel()])

# Convert Labels to Numbers

mapping = {
    "Iris-setosa":0,
    "Iris-versicolor":1,
    "Iris-virginica":2,
    "setosa":0,
    "versicolor":1,
    "virginica":2
}

Z = np.array([mapping[label] for label in Z])

Z = Z.reshape(xx.shape)

# Plot Decision Boundary

plt.figure(figsize=(8,6))

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X2_train[:,0],
    X2_train[:,1],
    c=[mapping[label] for label in y2_train]
)

plt.xlabel(df.columns[0])

plt.ylabel(df.columns[1])

plt.title("Decision Boundary using KNN")

plt.savefig("decision_boundary.png")

plt.show()

print("\nTask Completed Successfully!")