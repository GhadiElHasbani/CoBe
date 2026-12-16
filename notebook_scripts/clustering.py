import numpy as np
from sklearn.metrics import confusion_matrix


def get_accuracy_kmeans(kmeans_labels, y_labels, decided_labels, val: bool = False):
    kmeans_labels_decided = np.copy(kmeans_labels)
    y_labels = y_labels.astype(int)
    for i, label in enumerate(kmeans_labels):
        if label == 0:
            kmeans_labels_decided[i] = decided_labels[label]
        elif label == 1:
            kmeans_labels_decided[i] = decided_labels[label]
        elif label == 2:
            kmeans_labels_decided[i] = decided_labels[label]
        elif label == 3:
            kmeans_labels_decided[i] = decided_labels[label]
        elif label == 4:
            kmeans_labels_decided[i] = decided_labels[label]
    if not val:
        print(f"Train Accuracy:      {100 * np.sum(y_labels == kmeans_labels_decided) / len(y_labels)} %")
    else:
        print(f"Val Accuracy:      {100 * np.sum(y_labels == kmeans_labels_decided) / len(y_labels)} %")
    print(confusion_matrix(y_labels, kmeans_labels_decided))
    return kmeans_labels_decided
