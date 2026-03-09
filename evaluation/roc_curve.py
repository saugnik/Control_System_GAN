import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

scores = np.load("../dataset/anomaly_scores.npy")
labels = np.load("../dataset/true_labels.npy")

fpr, tpr, _ = roc_curve(labels, scores)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()