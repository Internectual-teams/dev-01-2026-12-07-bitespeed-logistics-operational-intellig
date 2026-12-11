
from pathlib import Path
import math

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from part1_ml_delay.data_prep import prepare_data


MODEL_PATH = Path(__file__).parent / "delay_model.pkl"


def evaluate_model(name, model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Minority-class metrics (delayed = 1)
    precision = precision_score(
        y_test, y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        pos_label=1,
        zero_division=0
    )

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    # Generate 2x2 confusion matrix
    cm = confusion_matrix(
        y_test, y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Manually calculate F1-score
    if precision + recall > 0:
        manual_f1 = (
            2 * precision * recall
        ) / (precision + recall)
    else:
        manual_f1 = 0.0

    # Verify F1 calculation
    assert math.isclose(
        f1,
        manual_f1,
        rel_tol=1e-9,
        abs_tol=1e-9
    ), "F1-score calculation mismatch"

    assert 0 <= f1 <= 1, "Invalid F1-score"

    assert cm.shape == (2, 2), (
        "Confusion matrix must be 2x2"
    )

    assert cm.sum() == len(y_test), (
        "Confusion matrix sample count mismatch"
    )

    # Structured evaluation report
    print("\n" + "=" * 60)
    print(f"MODEL: {name}")
    print("=" * 60)

    print("\nOverall Performance:")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nMinority Class Performance (Delayed = 1)")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print(f"Manual F1 : {manual_f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nConfusion Matrix Analysis:")
    print(f"True Negatives  : {tn}")
    print(f"False Positives : {fp}")
    print(f"False Negatives : {fn}")
    print(f"True Positives  : {tp}")

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "On-time (Majority)",
            "Delayed (Minority)"
        ],
        zero_division=0
    ))

    # Business-level minority-class analysis
    actual_delays = tp + fn
    predicted_delays = tp + fp

    print("\nMinority Class Analysis:")
    print(f"Actual delayed orders: {actual_delays}")
    print(f"Predicted delayed orders: {predicted_delays}")
    print(f"Correctly detected delays: {tp}")
    print(f"Missed delayed orders: {fn}")
    print(f"False delay alerts: {fp}")
    print(f"Delay detection rate: {recall:.2%}")

    if fn > 0:
        print(
            "Observation: The model missed some "
            "actual delayed deliveries."
        )
    else:
        print(
            "Observation: All actual delayed "
            "deliveries were detected."
        )

    if fp > 0:
        print(
            "Observation: The model generated "
            "unnecessary delay alerts."
        )

    print("\nF1-score assertion: PASSED")

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": roc_auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


def train_models():

    # Load cleaned dataset
    X, y = prepare_data()

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    # Define classifiers
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42
        )
    }

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    results = []
    best_model = None
    best_name = None
    best_score = -1.0

    for name, model in models.items():

        # Cross-validation using training data
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1"
        )

        mean_cv_f1 = cv_scores.mean()

        # Train classifier
        model.fit(X_train, y_train)

        # Evaluate classifier
        metrics = evaluate_model(
            name, model, X_test, y_test
        )

        results.append({
            "Model": name,
            "CV F1": mean_cv_f1,
            **metrics
        })

        # Select best model using CV F1
        if mean_cv_f1 > best_score:
            best_score = mean_cv_f1
            best_model = model
            best_name = name

    results_df = pd.DataFrame(results)

    # Compare both classifiers
    print("\n" + "=" * 60)
    print("CLASSIFIER COMPARISON REPORT")
    print("=" * 60)

    print(results_df.round(4).to_string(index=False))

    print("\nMinority Class Comparison (Delayed = 1):")

    print(results_df[[
        "Model",
        "Precision",
        "Recall",
        "F1-score",
        "FN",
        "FP"
    ]].round(4).to_string(index=False))

    # Majority-class baseline
    baseline_accuracy = (y_test == 0).mean()

    print("\nMajority Class Baseline:")
    print(f"Accuracy: {baseline_accuracy:.2%}")
    print("Delayed class recall: 0.00")
    print("Delayed class F1-score: 0.00")

    # Identify highest test F1 for reporting only
    best_test_f1 = results_df["F1-score"].max()

    best_test_models = results_df.loc[
        results_df["F1-score"] == best_test_f1,
        "Model"
    ].tolist()

    print("\nHighest minority-class test F1:")
    print(", ".join(best_test_models))
    print(f"Test F1-score: {best_test_f1:.4f}")

    # Save model selected using cross-validation
    joblib.dump(best_model, MODEL_PATH)

    print("\nSelected Model:", best_name)
    print(f"Best CV F1-score: {best_score:.4f}")
    print(f"Model saved to: {MODEL_PATH}")

    print("\nAll evaluation assertions passed.")

    return best_model, results_df


if __name__ == "__main__":
    train_models()
