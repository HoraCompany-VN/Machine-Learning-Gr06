"""Decision Tree: Gini from Scratch vs scikit-learn on Loan Approval Dataset."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import Decision_Tree

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = "H:\\HK1_2026-2027\\ML\\Lab\\data\\processed\\loan_approval_cleaned.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_DEPTH = 6
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 5
MIN_IMPURITY_DECREASE = 1e-12

"""
def gini(y: np.ndarray) -> float:
    #Gini impurity of a class-label array.
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return float(1.0 - np.sum(probabilities ** 2))


@dataclass
class Node:
    prediction: int
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None
    gain: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTreeScratch:
    #Binary CART-style decision tree using exhaustive Gini threshold search.
    def __init__(self, max_depth=6, min_samples_split=2,
                 min_samples_leaf=5, min_impurity_decrease=1e-12):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.root = None
        self.n_features_in_ = None
        self.feature_importances_ = None
        self.node_count_ = 0
        self.depth_ = 0

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        parent_gini = gini(y)
        best_gain, best_feature, best_threshold = 0.0, None, None

        for feature in range(n_features):
            order = np.argsort(X[:, feature], kind="mergesort")
            x_sorted = X[order, feature]
            y_sorted = y[order]
            # Class labels are encoded as 0/1.
            total_ones = int(np.sum(y_sorted == 1))
            left_ones = 0
            left_n = 0

            # A threshold is only useful between distinct adjacent values.
            for i in range(n_samples - 1):
                left_n += 1
                if y_sorted[i] == 1:
                    left_ones += 1
                right_n = n_samples - left_n
                if left_n < self.min_samples_leaf or right_n < self.min_samples_leaf:
                    continue
                if x_sorted[i] == x_sorted[i + 1]:
                    continue

                right_ones = total_ones - left_ones
                left_p = left_ones / left_n
                right_p = right_ones / right_n
                left_gini = 2 * left_p * (1 - left_p)
                right_gini = 2 * right_p * (1 - right_p)
                weighted_child_gini = (left_n / n_samples) * left_gini + (right_n / n_samples) * right_gini
                gain = parent_gini - weighted_child_gini

                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = x_sorted[i] + (x_sorted[i + 1] - x_sorted[i]) / 2.0

        if best_feature is None or best_gain < self.min_impurity_decrease:
            return None
        return best_feature, float(best_threshold), float(best_gain)

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int):
        self.node_count_ += 1
        self.depth_ = max(self.depth_, depth)
        values, counts = np.unique(y, return_counts=True)
        prediction = int(values[np.argmax(counts)])

        if (len(values) == 1 or depth >= self.max_depth
                or len(y) < self.min_samples_split):
            return Node(prediction=prediction)

        split = self._best_split(X, y)
        if split is None:
            return Node(prediction=prediction)

        feature, threshold, gain = split
        left_mask = X[:, feature] <= threshold
        if left_mask.sum() < self.min_samples_leaf or (~left_mask).sum() < self.min_samples_leaf:
            return Node(prediction=prediction)

        self.feature_importances_[feature] += gain * len(y)
        left = self._build(X[left_mask], y[left_mask], depth + 1)
        right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return Node(prediction, feature, threshold, left, right, gain)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.n_features_in_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_in_, dtype=float)
        self.node_count_ = 0
        self.depth_ = 0
        self.root = self._build(X, y, 0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _predict_one(self, row):
        node = self.root
        while not node.is_leaf:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.prediction

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row) for row in X], dtype=int)
"""

def evaluate(name, y_true, y_pred, fit_seconds, predict_seconds, depth, nodes):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (Approved=1)": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall (Approved=1)": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1-score (Approved=1)": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Fit time (seconds)": fit_seconds,
        "Predict time (seconds)": predict_seconds,
        "Tree depth": depth,
        "Node count": nodes,
    }

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if "loan_status" not in df.columns:
        raise ValueError("Dataset phải có cột loan_status")
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates().reset_index(drop=True)

    X_df = df.drop(columns=["loan_status"])
    # One-hot encoding is fitted before splitting only for fixed, known categories;
    # it does not use target information. Both models receive identical columns.
    X_df = pd.get_dummies(X_df, columns=["education", "self_employed"], dtype=int)
    feature_names = X_df.columns.tolist()
    X = X_df.to_numpy(dtype=float)
    y = (df["loan_status"].astype(str).str.strip() == "Approved").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scratch = Decision_Tree.DecisionTree(
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        min_impurity_decrease=MIN_IMPURITY_DECREASE,
    )
    start = perf_counter()
    scratch.fit(X_train, y_train)
    scratch_fit = perf_counter() - start
    start = perf_counter()
    pred_scratch = scratch.predict(X_test)
    scratch_predict = perf_counter() - start

    library = DecisionTreeClassifier(
        criterion="gini",
        splitter="best",
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
    )
    start = perf_counter()
    library.fit(X_train, y_train)
    library_fit = perf_counter() - start
    start = perf_counter()
    pred_library = library.predict(X_test)
    library_predict = perf_counter() - start

    results = [
        evaluate("Build from Scratch", y_test, pred_scratch, scratch_fit,
                 scratch_predict, scratch.depth_, scratch.node_count_),
        evaluate("Scikit-learn", y_test, pred_library, library_fit,
                 library_predict, library.get_depth(), library.tree_.node_count),
    ]
    results_df = pd.DataFrame(results)
    results_df.to_csv(BASE_DIR / "decision_tree_comparison_results.csv", index=False)

    print("=" * 72)
    print("LOAN APPROVAL - DECISION TREE: FROM SCRATCH vs SCIKIT-LEARN")
    print("=" * 72)
    print(f"Dataset: {len(df)} rows | Features after encoding: {X.shape[1]}")
    print(f"Train: {len(y_train)} | Test: {len(y_test)} | Random state: {RANDOM_STATE}")
    print(f"Target distribution: Approved={int(y.sum())}, Rejected={int((1-y).sum())}")
    print("\nParameters shared by both models:")
    print(f"criterion=Gini, max_depth={MAX_DEPTH}, min_samples_split={MIN_SAMPLES_SPLIT}, min_samples_leaf={MIN_SAMPLES_LEAF}")
    print("\nCOMPARISON:")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    for name, pred in [("BUILD FROM SCRATCH", pred_scratch), ("SCIKIT-LEARN", pred_library)]:
        print(f"\n{name} - CONFUSION MATRIX [ [TN, FP], [FN, TP] ]:")
        print(confusion_matrix(y_test, pred, labels=[0, 1]))
        print(classification_report(y_test, pred, target_names=["Rejected", "Approved"], digits=4, zero_division=0))

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Scratch importance": scratch.feature_importances_,
        "Scikit-learn importance": library.feature_importances_,
    }).sort_values("Scikit-learn importance", ascending=False)
    importance.to_csv(BASE_DIR / "decision_tree_feature_importance.csv", index=False)
    print("\nTOP FEATURE IMPORTANCE (Scikit-learn):")
    print(importance.head(10).to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    summary = {
        "rows": len(df), "features_after_encoding": X.shape[1],
        "train_rows": len(y_train), "test_rows": len(y_test),
        "parameters": {"criterion": "gini", "max_depth": MAX_DEPTH,
                       "min_samples_split": MIN_SAMPLES_SPLIT,
                       "min_samples_leaf": MIN_SAMPLES_LEAF,
                       "test_size": TEST_SIZE, "random_state": RANDOM_STATE},
        "results": results,
        "scratch_confusion_matrix": confusion_matrix(y_test, pred_scratch, labels=[0, 1]).tolist(),
        "sklearn_confusion_matrix": confusion_matrix(y_test, pred_library, labels=[0, 1]).tolist(),
    }
    (BASE_DIR / "decision_tree_comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nĐã lưu: decision_tree_comparison_results.csv")
    print("Đã lưu: decision_tree_feature_importance.csv")
    print("Đã lưu: decision_tree_comparison_summary.json")


if __name__ == "__main__":
    main()
