
from pathlib import Path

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


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }


def train_models():

    # Load preprocessed data from W4-01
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

    # Define baseline classifiers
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

        print(f"\nTraining {name}...")

        # Model selection using training data only
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1"
        )

        mean_cv_f1 = cv_scores.mean()

        # Train model on complete training set
        model.fit(X_train, y_train)

        # Evaluate on held-out test data
        metrics = evaluate_model(
            model, X_test, y_test
        )

        results.append({
            "Model": name,
            "CV F1": mean_cv_f1,
            **metrics
        })

        print("\nClassification report:")
        print(classification_report(
            y_test,
            model.predict(X_test),
            zero_division=0
        ))

        print("Confusion matrix:")
        print(confusion_matrix(
            y_test,
            model.predict(X_test),
            labels=[0, 1]
        ))

        # Select best model using CV F1
        if mean_cv_f1 > best_score:
            best_score = mean_cv_f1
            best_model = model
            best_name = name

    results_df = pd.DataFrame(results)

    print("\nModel comparison:")
    print(results_df.round(4).to_string(index=False))

    # Save best trained model
    joblib.dump(best_model, MODEL_PATH)

    print(f"\nBest model: {best_name}")
    print(f"Best CV F1-score: {best_score:.4f}")
    print(f"Model saved to: {MODEL_PATH}")

    return best_model, results_df


if __name__ == "__main__":
    train_models()
