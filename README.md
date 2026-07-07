# Elevate Labs - AI & ML Internship

# Task 6: K-Nearest Neighbors (KNN) Classification

## Objective

The objective of this task is to understand and implement the K-Nearest Neighbors (KNN) algorithm for classification problems using the Iris dataset. The model is trained, evaluated, and analyzed by experimenting with different values of K and visualizing the decision boundaries.

---

## Tools Used

- Python
- Visual Studio Code
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## Dataset

- Iris Dataset (`Iris.csv`)

The dataset contains measurements of iris flowers and classifies them into three species:
- Iris-setosa
- Iris-versicolor
- Iris-virginica

---

## Steps Performed

### 1. Imported Required Libraries
Imported all necessary Python libraries for data preprocessing, model training, visualization, and evaluation.

### 2. Loaded the Dataset
Loaded the Iris dataset into a Pandas DataFrame and displayed the first five rows.

### 3. Explored the Dataset
- Checked dataset information.
- Verified data types.
- Removed the unnecessary `Id` column.

### 4. Selected Features and Target
- Input Features (`X`): Sepal Length, Sepal Width, Petal Length, Petal Width
- Target (`y`): Species

### 5. Split the Dataset
Split the dataset into:
- 80% Training Data
- 20% Testing Data

using Scikit-learn's `train_test_split()` function.

### 6. Feature Normalization
Applied `StandardScaler` to normalize all numerical features before training the KNN model.

### 7. Built the KNN Classifier
Used the `KNeighborsClassifier` from Scikit-learn to train the classification model.

### 8. Experimented with Different K Values
Tested K values from **1 to 15** and compared the accuracy of each model.

### 9. Model Evaluation
Evaluated the final model using:
- Accuracy Score
- Confusion Matrix
- Classification Report

### 10. Accuracy vs K Graph
Plotted the relationship between the number of neighbors (K) and model accuracy to identify the optimal K value.

### 11. Decision Boundary Visualization
Visualized the decision boundaries using the first two features of the Iris dataset to understand how KNN classifies different regions.

---

## Model Evaluation

The following evaluation techniques were used:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Accuracy vs K Graph
- Decision Boundary Visualization

---

## Files Included

- task6.py
- Iris.csv
- confusion_matrix.png
- accuracy_vs_k.png
- decision_boundary.png
- README.md

---

## Results

Successfully implemented the K-Nearest Neighbors (KNN) classification algorithm using the Iris dataset. The model was trained after normalizing the features, evaluated using multiple performance metrics, and analyzed by testing different values of K. Decision boundaries were visualized to understand how the classifier separates different Iris species.

---

## Learning Outcomes

- Learned the working principle of the K-Nearest Neighbors (KNN) algorithm.
- Understood why feature normalization is important in distance-based algorithms.
- Implemented KNN using Scikit-learn.
- Compared model performance using different values of K.
- Evaluated the classifier using Accuracy Score, Confusion Matrix, Precision, Recall, and F1-Score.
- Visualized the relationship between K and model accuracy.
- Understood how decision boundaries help explain classification models.

---

## Repository Structure

```

Elevate-Labs-Task-6
│
├── Iris.csv
├── task6.py
├── confusion_matrix.png
├── accuracy_vs_k.png
├── decision_boundary.png
└── README.md

```

---

## Conclusion

This task provided practical experience with the K-Nearest Neighbors (KNN) algorithm for multi-class classification. By normalizing the features, experimenting with different K values, evaluating model performance, and visualizing decision boundaries, a deeper understanding of instance-based learning and classification techniques was achieved.
