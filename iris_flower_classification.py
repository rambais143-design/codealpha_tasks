
# 📦 Import necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 📥 Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

# 👀 View the dataset
print("First 5 rows of the dataset:")
print(df.head())

# 📊 Visualize the data
sns.pairplot(df, hue='species')
plt.suptitle("Iris Flower Pairplot", y=1.02)
plt.show()

# 🧪 Split the dataset into features and target
X = df.drop('species', axis=1)
y = df['species']

# 📤 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 📏 Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 🧠 Train the model using KNN
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# 🔍 Make predictions
y_pred = model.predict(X_test)

# 🧮 Evaluate the model
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
