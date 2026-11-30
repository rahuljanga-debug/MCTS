"""
Final evaluation and artifact generation for the MCTS-selected
multimodal data preparation configuration.

Run:
    python -m mcts.final_evaluation

Methodology:
1. MCTS configuration is fixed before test evaluation.
2. TF-IDF is fitted on training text only.
3. Image scaler is fitted on training image features only.
4. Classifier is trained on training records only.
5. Test data is used only for final evaluation.
"""

import os
import json
import time
import joblib
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import (
    issparse,
    save_npz,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    classification_report,
)

from mcts import pipeline
from mcts import evaluation
from mcts.feature_extraction import extract_features


# =========================================================
# 1. CONFIGURATION
# =========================================================

BEST_CONFIG = {
    "lowercase": True,
    "stop_words": None,
    "ngram_range": (1, 1),
    "max_text_features": 10000,

    "image_size": (64, 64),
    "hog_orientations": 9,
    "pixels_per_cell": (16, 16),
    "colour_bins": 8,

    "image_normalization": "standard",

    "text_weight": 1.0,
    "image_weight": 0.5,
}

EXPECTED_CONFIG_ID = "7d2c3789b0b33282ae11"

CACHE_DIR = Path("mcts/outputs/cache")
OUTPUT_DIR = Path("final_research_outputs")

CONFIG_DIR = OUTPUT_DIR / "configuration"
PREPROCESS_DIR = OUTPUT_DIR / "preprocessing"
MODEL_DIR = OUTPUT_DIR / "models"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
EXECUTION_DIR = OUTPUT_DIR / "execution"


# =========================================================
# 2. CREATE OUTPUT DIRECTORIES
# =========================================================

def create_directories():

    directories = [
        CONFIG_DIR,
        PREPROCESS_DIR / "text_features",
        PREPROCESS_DIR / "image_features",
        PREPROCESS_DIR / "fused_features",
        MODEL_DIR,
        EVALUATION_DIR,
        EXECUTION_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# =========================================================
# 3. SAVE SELECTED CONFIGURATION
# =========================================================

def save_configuration():

    pipeline.validate_configuration(BEST_CONFIG)

    config_id = pipeline.get_configuration_id(BEST_CONFIG)

    if config_id != EXPECTED_CONFIG_ID:
        raise ValueError(
            "Configuration ID mismatch!\n"
            f"Expected: {EXPECTED_CONFIG_ID}\n"
            f"Actual: {config_id}"
        )

    configuration_data = {
        "configuration_id": config_id,
        "algorithm": "Monte Carlo Tree Search",
        "selection_metric": "Development Macro F1",
        "best_development_macro_f1": 0.458657,
        "configuration": BEST_CONFIG,
    }

    output_path = CONFIG_DIR / "best_configuration.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            configuration_data,
            file,
            indent=4,
            default=list,
        )

    print("\nSelected configuration saved.")
    print("Configuration ID:", config_id)

    return config_id


# =========================================================
# 4. LOAD COMPLETE DATASET
# =========================================================

def load_complete_dataset():

    print("\nLoading train, development and test records...")

    start = time.perf_counter()

    from baseline.baseline import load_dataset

    df = load_dataset(
        splits=("train", "dev", "test")
    )

    df = df.reset_index(drop=True)

    expected_splits = {"train", "dev", "test"}
    actual_splits = set(df["split"].unique())

    if actual_splits != expected_splits:
        raise ValueError(
            f"Unexpected dataset splits: {actual_splits}"
        )

    counts = df["split"].value_counts()

    print("\nDataset split counts:")
    print(counts)

    expected_counts = {
        "train": 14161,
        "dev": 2396,
        "test": 7103,
    }

    for split, expected in expected_counts.items():

        actual = int(counts.get(split, 0))

        if actual != expected:
            raise ValueError(
                f"{split} count mismatch. "
                f"Expected {expected}, got {actual}."
            )

    elapsed = time.perf_counter() - start

    print("\nTotal usable records:", len(df))
    print("Unique genres:", len({
        genre
        for genres in df["genres"]
        for genre in genres
    }))

    return df, elapsed


# =========================================================
# 5. EXTRACT TARGET LABELS
# =========================================================

def prepare_targets(df):

    train_indices = np.flatnonzero(
        df["split"].to_numpy() == "train"
    )

    dev_indices = np.flatnonzero(
        df["split"].to_numpy() == "dev"
    )

    test_indices = np.flatnonzero(
        df["split"].to_numpy() == "test"
    )

    train_genres = df.iloc[train_indices]["genres"].tolist()
    dev_genres = df.iloc[dev_indices]["genres"].tolist()
    test_genres = df.iloc[test_indices]["genres"].tolist()

    from sklearn.preprocessing import MultiLabelBinarizer

    mlb = MultiLabelBinarizer()

    # Fit label encoder using training labels only.
    Y_train = mlb.fit_transform(train_genres)

    Y_dev = mlb.transform(dev_genres)
    Y_test = mlb.transform(test_genres)

    print("\nGenre classes:", len(mlb.classes_))
    print("Training target shape:", Y_train.shape)
    print("Development target shape:", Y_dev.shape)
    print("Test target shape:", Y_test.shape)

    return (
        mlb,
        Y_train,
        Y_dev,
        Y_test,
        train_indices,
        dev_indices,
        test_indices,
    )


# =========================================================
# 6. EXTRACT TEXT AND IMAGE FEATURES
# =========================================================

def extract_all_features(df):

    print("\nExtracting selected configuration features...")

    start = time.perf_counter()

    X_text, X_image, vectorizer = extract_features(
        df,
        BEST_CONFIG,
        CACHE_DIR,
    )

    elapsed = time.perf_counter() - start

    print("\nFeature extraction completed.")
    print("Text feature matrix:", X_text.shape)
    print("Image feature matrix:", X_image.shape)

    return X_text, X_image, vectorizer, elapsed


# =========================================================
# 7. APPLY IMAGE NORMALIZATION
# =========================================================

def normalize_image_features(X_image, train_indices):

    print("\nApplying image normalization...")

    X_image, scaler = evaluation.prepare_image_features(
        X_image,
        train_indices,
        BEST_CONFIG["image_normalization"],
    )

    print("Image normalization completed.")

    return X_image, scaler


# =========================================================
# 8. APPLY MULTIMODAL FUSION
# =========================================================

def fuse_features(X_text, X_image):

    print("\nApplying multimodal feature fusion...")

    X_fused = evaluation.combine_features(
        X_text,
        X_image,
        BEST_CONFIG["text_weight"],
        BEST_CONFIG["image_weight"],
    )

    print("Fused feature shape:", X_fused.shape)

    return X_fused


# =========================================================
# 9. SAVE FEATURE MATRICES
# =========================================================

def save_matrix(matrix, output_path):

    """
    Save sparse matrices as NPZ.
    Save dense matrices as NPY.

    This prevents CSR matrix conversion errors.
    """

    output_path = Path(output_path)

    if issparse(matrix):

        sparse_path = output_path.with_suffix(".npz")

        save_npz(
            sparse_path,
            matrix,
            compressed=True,
        )

        print(
            f"Saved sparse matrix: {sparse_path.name} "
            f"| Shape: {matrix.shape}"
        )

    else:

        dense_path = output_path.with_suffix(".npy")

        np.save(
            dense_path,
            np.asarray(matrix, dtype=np.float32),
        )

        print(
            f"Saved dense matrix: {dense_path.name} "
            f"| Shape: {matrix.shape}"
        )


def save_feature_matrices(
    X_text,
    X_image,
    X_fused,
    train_indices,
    dev_indices,
    test_indices,
):

    print("\nSaving processed feature matrices...")

    splits = {
        "train": train_indices,
        "dev": dev_indices,
        "test": test_indices,
    }

    for split, indices in splits.items():

        print(f"\nSaving {split} feature matrices...")

        # TEXT FEATURES
        save_matrix(
            X_text[indices],
            PREPROCESS_DIR
            / "text_features"
            / f"{split}_text_features",
        )

        # IMAGE FEATURES
        # FIX: Image features may be CSR sparse matrices.
        save_matrix(
            X_image[indices],
            PREPROCESS_DIR
            / "image_features"
            / f"{split}_image_features",
        )

        # FUSED FEATURES
        save_matrix(
            X_fused[indices],
            PREPROCESS_DIR
            / "fused_features"
            / f"{split}_fused_features",
        )

        print(
            f"{split}: {len(indices)} records saved."
        )

    print("\nAll feature matrices saved successfully.")


# =========================================================
# 10. TRAIN FINAL CLASSIFIER
# =========================================================

def train_final_classifier(
    X_fused,
    Y_train,
    train_indices,
):

    print("\nTraining final One-vs-Rest LinearSVC...")

    X_train = X_fused[train_indices]

    start = time.perf_counter()

    classifier, training_seconds = evaluation.train_classifier(
        X_train,
        Y_train,
    )

    elapsed = time.perf_counter() - start

    print("\nFinal classifier training completed.")

    return classifier, elapsed


# =========================================================
# 11. EVALUATE DEVELOPMENT AND TEST SETS
# =========================================================

def calculate_metrics(
    classifier,
    X,
    Y,
    split_name,
):

    print(f"\nEvaluating {split_name} split...")

    prediction_start = time.perf_counter()

    Y_pred = classifier.predict(X)

    prediction_time = (
        time.perf_counter() - prediction_start
    )

    metrics = {

        "accuracy_subset": float(
            accuracy_score(Y, Y_pred)
        ),

        "macro_precision": float(
            precision_score(
                Y,
                Y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "micro_precision": float(
            precision_score(
                Y,
                Y_pred,
                average="micro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                Y,
                Y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "micro_recall": float(
            recall_score(
                Y,
                Y_pred,
                average="micro",
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                Y,
                Y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "micro_f1": float(
            f1_score(
                Y,
                Y_pred,
                average="micro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                Y,
                Y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "hamming_loss": float(
            hamming_loss(Y, Y_pred)
        ),

        "prediction_time_seconds": float(
            prediction_time
        ),
    }

    print("\n" + "=" * 50)
    print(f"{split_name.upper()} RESULTS")
    print("=" * 50)

    for name, value in metrics.items():
        print(f"{name:30}: {value:.6f}")

    return metrics, Y_pred


# =========================================================
# 12. SAVE CLASSIFICATION REPORT
# =========================================================

def save_classification_report(
    Y_test,
    Y_pred,
    genre_names,
):

    report = classification_report(
        Y_test,
        Y_pred,
        target_names=genre_names,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        EVALUATION_DIR / "test_classification_report.csv"
    )

    print("\nClassification report saved.")


# =========================================================
# 13. SAVE TEST PREDICTIONS
# =========================================================

def save_predictions(
    df,
    test_indices,
    Y_pred,
    genre_names,
):

    records = []

    test_df = df.iloc[test_indices].reset_index(drop=True)

    for index, row in test_df.iterrows():

        predicted_genres = [
            genre_names[i]
            for i, value in enumerate(Y_pred[index])
            if value == 1
        ]

        actual_genres = row["genres"]

        records.append({

            "movie_id": row["movie_id"],

            "actual_genres": "|".join(actual_genres),

            "predicted_genres": "|".join(predicted_genres),

            "correct_prediction": int(
                set(actual_genres) == set(predicted_genres)
            ),
        })

    predictions_df = pd.DataFrame(records)

    predictions_df.to_csv(
        EVALUATION_DIR / "test_predictions.csv",
        index=False,
    )

    print("\nTest predictions saved.")


# =========================================================
# 14. SAVE MODELS AND PREPROCESSORS
# =========================================================

def save_models(
    vectorizer,
    scaler,
    classifier,
    mlb,
):

    print("\nSaving trained models and preprocessing objects...")

    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.joblib",
    )

    if scaler is not None:

        joblib.dump(
            scaler,
            MODEL_DIR / "image_scaler.joblib",
        )

    joblib.dump(
        classifier,
        MODEL_DIR / "final_classifier.joblib",
    )

    joblib.dump(
        mlb,
        MODEL_DIR / "genre_encoder.joblib",
    )

    print("All fitted objects saved.")


# =========================================================
# 15. SAVE EXPERIMENTAL METRICS
# =========================================================

def save_metrics(
    dev_metrics,
    test_metrics,
    config_id,
):

    results = {

        "experiment": (
            "MCTS-Based Automated Data Preparation, "
            "Alignment and Fusion for Multimodal Datasets"
        ),

        "configuration_id": config_id,

        "primary_metric": "Macro F1",

        "development_metrics": dev_metrics,

        "test_metrics": test_metrics,
    }

    with open(
        EVALUATION_DIR / "evaluation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    # Also save a compact CSV summary.
    summary = []

    for split_name, metric_values in [
        ("development", dev_metrics),
        ("test", test_metrics),
    ]:

        row = {"split": split_name}
        row.update(metric_values)
        summary.append(row)

    pd.DataFrame(summary).to_csv(
        EVALUATION_DIR / "evaluation_metrics.csv",
        index=False,
    )

    print("\nEvaluation metrics saved.")


# =========================================================
# 16. SAVE RUNTIME DETAILS
# =========================================================

def save_runtime_report(
    loading_time,
    feature_time,
    training_time,
    total_time,
    train_indices,
    dev_indices,
    test_indices,
    X_text,
    X_image,
    X_fused,
    config_id,
):

    runtime_report = {

        "dataset_loading_seconds": float(loading_time),

        "feature_extraction_seconds": float(feature_time),

        "classifier_training_seconds": float(training_time),

        "total_execution_seconds": float(total_time),

        "train_records": int(len(train_indices)),

        "development_records": int(len(dev_indices)),

        "test_records": int(len(test_indices)),

        "text_feature_count": int(X_text.shape[1]),

        "image_feature_count": int(X_image.shape[1]),

        "fused_feature_count": int(X_fused.shape[1]),

        "configuration_id": config_id,
    }

    with open(
        EXECUTION_DIR / "runtime_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            runtime_report,
            file,
            indent=4,
        )

    print("\nRuntime report saved.")


# =========================================================
# 17. MAIN EXECUTION
# =========================================================

def main():

    total_start = time.perf_counter()

    create_directories()

    # Fix selected configuration before test evaluation.
    config_id = save_configuration()

    # -----------------------------------------------------
    # Load complete dataset
    # -----------------------------------------------------

    df, loading_time = load_complete_dataset()

    (
        mlb,
        Y_train,
        Y_dev,
        Y_test,
        train_indices,
        dev_indices,
        test_indices,
    ) = prepare_targets(df)

    # -----------------------------------------------------
    # Extract features
    # -----------------------------------------------------

    (
        X_text,
        X_image,
        vectorizer,
        feature_time,
    ) = extract_all_features(df)

    # -----------------------------------------------------
    # Image normalization
    # -----------------------------------------------------

    X_image, scaler = normalize_image_features(
        X_image,
        train_indices,
    )

    # -----------------------------------------------------
    # Multimodal fusion
    # -----------------------------------------------------

    X_fused = fuse_features(
        X_text,
        X_image,
    )

    # -----------------------------------------------------
    # Save processed feature matrices
    # -----------------------------------------------------

    save_feature_matrices(
        X_text,
        X_image,
        X_fused,
        train_indices,
        dev_indices,
        test_indices,
    )

    # -----------------------------------------------------
    # Train classifier using training data only
    # -----------------------------------------------------

    classifier, training_time = train_final_classifier(
        X_fused,
        Y_train,
        train_indices,
    )

    # -----------------------------------------------------
    # Development and test evaluation
    # -----------------------------------------------------

    X_dev = X_fused[dev_indices]
    X_test = X_fused[test_indices]

    dev_metrics, Y_dev_pred = calculate_metrics(
        classifier,
        X_dev,
        Y_dev,
        "development",
    )

    test_metrics, Y_test_pred = calculate_metrics(
        classifier,
        X_test,
        Y_test,
        "test",
    )

    # -----------------------------------------------------
    # Save evaluation artifacts
    # -----------------------------------------------------

    save_classification_report(
        Y_test,
        Y_test_pred,
        mlb.classes_,
    )

    save_predictions(
        df,
        test_indices,
        Y_test_pred,
        mlb.classes_,
    )

    # Save true and predicted test labels.
    np.save(
        EVALUATION_DIR / "Y_test_true.npy",
        Y_test,
    )

    np.save(
        EVALUATION_DIR / "Y_test_predicted.npy",
        Y_test_pred,
    )

    # Save fitted models and preprocessing objects.
    save_models(
        vectorizer,
        scaler,
        classifier,
        mlb,
    )

    # Save evaluation metrics.
    save_metrics(
        dev_metrics,
        test_metrics,
        config_id,
    )

    # -----------------------------------------------------
    # Runtime report
    # -----------------------------------------------------

    total_time = time.perf_counter() - total_start

    save_runtime_report(
        loading_time,
        feature_time,
        training_time,
        total_time,
        train_indices,
        dev_indices,
        test_indices,
        X_text,
        X_image,
        X_fused,
        config_id,
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL EXPERIMENT COMPLETED")
    print("=" * 60)

    print("Configuration:", config_id)

    print(
        "Development Macro F1:",
        f"{dev_metrics['macro_f1']:.6f}",
    )

    print(
        "Test Macro F1:",
        f"{test_metrics['macro_f1']:.6f}",
    )

    print(
        "Test Micro F1:",
        f"{test_metrics['micro_f1']:.6f}",
    )

    print(
        "Test Hamming Loss:",
        f"{test_metrics['hamming_loss']:.6f}",
    )

    print(
        "Total runtime:",
        f"{total_time / 60:.2f} minutes",
    )

    print("\nOutputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()