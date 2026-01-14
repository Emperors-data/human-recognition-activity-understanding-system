"""
Train activity classifier using MPOSE2021 pose-only dataset.

- Uses mpose.MPOSE with pose_extractor='openpose'
- Reduces 20 actions to a smaller set aligned with your project:
    walking, running, standing_like, sitting_like, interacting
- Trains a KNN classifier and saves it to models/activity_mpose_knn.pkl
"""

from pathlib import Path
import numpy as np
import mpose                           # pip install mpose
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True, parents=True)


def load_mpose(split=1):
    """
    Load MPOSE2021 pose sequences using current mpose API.

    Uses OpenPose poses, then applies scale_and_center() normalization.

    Returns:
        X_train, y_train, X_test, y_test
        X_* shape: (N, T, J, C)
    """
    dataset = mpose.MPOSE(
        pose_extractor="openpose",
        split=split,        # 1, 2, or 3
        preprocess=None,    # we call scale_and_center() next
        config_file=None,
        velocities=False,
        remove_zip=False,
        overwrite=False,
        verbose=True,
    )

    # center poses and resize to common scale
    dataset.scale_and_center()

    # get data as numpy arrays
    X_train, y_train, X_test, y_test = dataset.get_data()

    return X_train, np.array(y_train), X_test, np.array(y_test)


def reduce_labels(y):
    """
    Map numeric MPOSE labels 0..19 to high-level activities.

    y is an array of np.int64 like [0,1,...,19].
    Adjust mapping below if you want different groupings.
    """

    # Example grouping: tune as you like after checking docs [web:62][web:66]
    mapping = {
        0: "walking",
        1: "walking",
        2: "running",
        3: "running",
        4: "running",
        5: "standing_like",
        6: "sitting_like",
        7: "sitting_like",
        8: "interacting",
        9: "interacting",
        10: "walking",
        11: "running",
        12: "standing_like",
        13: "sitting_like",
        14: "interacting",
        15: "walking",
        16: "running",
        17: "standing_like",
        18: "sitting_like",
        19: "interacting",
    }

    new_y = []
    keep_idx = []

    for i, lab in enumerate(y):
        lab_int = int(lab)  # convert np.int64 → int
        if lab_int in mapping:
            new_y.append(mapping[lab_int])
            keep_idx.append(i)

    return np.array(new_y), np.array(keep_idx, dtype=int)



def temporal_pooling(X):
    """
    Convert sequence (T, J, C) into single feature vector.

    X shape: (N, T, J, C) -> (N, J*C) via mean over time.
    """
    X_mean = X.mean(axis=1)            # (N, J, C)
    N, J, C = X_mean.shape
    return X_mean.reshape(N, J * C)    # (N, J*C)


def train_activity_classifier():
    # 1. Load original data (this will download MPOSE to ./data/ on first use)
    X_train, y_train, X_test, y_test = load_mpose()

    # Uncomment this once to see raw labels, then adapt reduce_labels() above:
    print("Unique raw labels:", sorted(set(int(a) for a in y_train)))


    # 2. Reduce labels to your set
    y_train_red, keep_train = reduce_labels(y_train)
    y_test_red, keep_test = reduce_labels(y_test)

    X_train_red = X_train[keep_train]
    X_test_red = X_test[keep_test]

    print("After label reduction:")
    print(" Train:", X_train_red.shape, "Test:", X_test_red.shape)
    print(" Classes:", set(y_train_red))

    if len(set(y_train_red)) == 0:
        raise RuntimeError(
            "Mapping did not match any labels. "
            "Uncomment print(sorted(set(y_train))) in train_activity_classifier() "
            "and fix reduce_labels()."
        )

    # 3. Temporal pooling -> feature vectors
    X_train_feat = temporal_pooling(X_train_red)
    X_test_feat = temporal_pooling(X_test_red)

    # 4. Train KNN classifier
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_feat, y_train_red,
        test_size=0.2,
        random_state=42,
        stratify=y_train_red
    )

    clf = KNeighborsClassifier(n_neighbors=7, weights="distance")
    clf.fit(X_tr, y_tr)

    print("\nValidation report:")
    print(classification_report(y_val, clf.predict(X_val)))

    print("\nTest report:")
    print(classification_report(y_test_red, clf.predict(X_test_feat)))

    # 5. Save model
    out_path = MODELS_DIR / "activity_mpose_knn.pkl"
    joblib.dump(clf, out_path)
    print(f"\nSaved activity classifier to {out_path.resolve()}")


if __name__ == "__main__":
    train_activity_classifier()
