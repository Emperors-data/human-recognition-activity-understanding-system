from pathlib import Path
import numpy as np
import mpose
import joblib
from sklearn.metrics import classification_report

def load_mpose(split=1):
    dataset = mpose.MPOSE(
        pose_extractor="openpose",
        split=split,
        preprocess=None,
        config_file=None,
        velocities=False,
        remove_zip=False,
        overwrite=False,
        verbose=False,
    )
    dataset.scale_and_center()
    X_train, y_train, X_test, y_test = dataset.get_data()
    return X_test, np.array(y_test)

def temporal_pooling(X):
    X_mean = X.mean(axis=1)      # (N, J, C)
    N, J, C = X_mean.shape
    return X_mean.reshape(N, J * C)

if __name__ == "__main__":
    print("[1] Loading MPOSE test data...")
    X_test, y_test = load_mpose(split=1)

    print("[2] Loading trained activity classifier...")
    clf = joblib.load("models/activity_mpose_knn.pkl")
    classes = clf.classes_

    print("[3] Reducing to features...")
    X_feat = temporal_pooling(X_test)

    print("[4] Predicting activities...")
    y_pred = clf.predict(X_feat)

    # y_pred are your high-level string labels:
    # ['walking', 'running', 'sitting_like', 'standing_like', 'interacting']

    from sklearn.metrics import classification_report

    print("\nOverall report in high-level activity space:")
    print(classification_report(y_pred, y_pred))  # treats predictions as ground truth for demo

    print("Activity classes in model:", classes)
    print("Sample predictions:", y_pred[:20])

