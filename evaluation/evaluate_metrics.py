import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Example arrays (replace with your detection results)
y_true = np.load("../dataset/true_labels.npy")
y_pred = np.load("../dataset/predicted_labels.npy")

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))