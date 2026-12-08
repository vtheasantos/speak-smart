import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

with open("data/hog_features.pkl", "rb") as f:
    X, y = pickle.load(f)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, class_weight="balanced")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=["Absent", "Active"]))

with open("model/svm_model.pkl", "wb") as f:
    pickle.dump(clf, f)
print("Model saved to model/svm_model.pkl")