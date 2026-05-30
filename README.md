# bhaveshwagh.2
PHISHING DETECTION
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("emails.csv")

# Features and labels
X = data["text"]
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Machine Learning Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print(" PHISHING EMAIL DETECTION")
print("==============================")

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(5, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Phishing', 'Safe'],
    yticklabels=['Phishing', 'Safe']
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

# Custom Email Test
print("\n==============================")
print(" TEST CUSTOM EMAIL")
print("==============================")

sample_email = input("\nEnter Email Text: ")

prediction = model.predict([sample_email])

print("\nPrediction:", prediction[0].up



# Phishing Email Detection Model

## Overview
This project is a machine learning based phishing email detection system developed using Python and Scikit-learn.

The model classifies emails as:
- Phishing
- Safe

using textual content and suspicious URL analysis.

---

## Features
- Train on phishing and safe email dataset
- Extract email features using TF-IDF
- Detect suspicious phishing emails
- Display model accuracy
- Generate confusion matrix
- Test custom email input

---

## Technologies Used
- Python
- Scikit-learn
- Pandas
- Matplotlib
- Seaborn

---

## Installation

Install required libraries:

```bash
pip install -r requirements.txt


REQUIREMENTS
pandas
scikit-learn
matplotlib
seaborn
