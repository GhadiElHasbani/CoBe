from sklearn import svm
from sklearn.metrics import confusion_matrix
import numpy as np


def build_SVM(X_train_pc, Y_train,
                X_val_pc, Y_val,
                kernels = ("linear", "poly", "rbf")):
    # fit the model
    clfs = []
    for kernel in kernels:
        clf = svm.SVC(kernel=kernel, gamma=2)
        clfs.append(clf)
        clf.fit(X_train_pc, Y_train)
        print(kernel)
        print(f"Train Accuracy:      {100 * np.sum(Y_train == clf.predict(X_train_pc)) / len(Y_train)} %")
        print(f"Validation Accuracy: {100 * np.sum(Y_val == clf.predict(X_val_pc)) / len(Y_val)} %")
        print(confusion_matrix(Y_train, clf.predict(X_train_pc)))
        print(confusion_matrix(Y_val, clf.predict(X_val_pc)))

