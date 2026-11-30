import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import issparse, save_npz
from joblib import dump


OUTPUT_DIR = Path("final_research_outputs")


def save_matrix(matrix, file_path):
    """
    Save sparse matrices as NPZ and dense matrices as NPY.
    """

    file_path = Path(file_path)

    if issparse(matrix):
        save_npz(file_path.with_suffix(".npz"), matrix)
    else:
        np.save(file_path.with_suffix(".npy"), np.asarray(matrix))


def export_artifacts(
    classifier,
    vectorizer,
    scaler,
    mlb,
    configuration,
    X_text,
    X_image,
    X_combined,
    X_train,
    X_test,
    Y_test,
    Y_pred,
    df,
    metrics,
    stage_timings=None,
    output_dir=OUTPUT_DIR
):
    """
    Export all final evaluation artifacts.

    Important:
    - classifier must be fitted on training data.
    - vectorizer must be fitted on training text only.
    - scaler must be fitted on training image features only.
    - Y_test and Y_pred must correspond to the test split.
    """

    start = time.perf_counter()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------
    # 1. SAVE TRAINED MODEL AND PREPROCESSORS
    # ------------------------------------------------

    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)

    dump(
        classifier,
        model_dir / "final_classifier.joblib"
    )

    dump(
        vectorizer,
        model_dir / "tfidf_vectorizer.joblib"
    )

    dump(
        mlb,
        model_dir / "genre_label_encoder.joblib"
    )

    if scaler is not None:
        dump(
            scaler,
            model_dir / "image_scaler.joblib"
        )

    # ------------------------------------------------
    # 2. SAVE SELECTED CONFIGURATION
    # ------------------------------------------------

    with open(
        output_dir / "selected_configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
            default=list
        )

    # ------------------------------------------------
    # 3. SAVE FEATURE MATRICES
    # ------------------------------------------------

    feature_dir = output_dir / "feature_matrices"
    feature_dir.mkdir(exist_ok=True)

    save_matrix(
        X_text,
        feature_dir / "text_features"
    )

    save_matrix(
        X_image,
        feature_dir / "image_features"
    )

    save_matrix(
        X_combined,
        feature_dir / "multimodal_features"
    )

    save_matrix(
        X_train,
        feature_dir / "training_features"
    )

    save_matrix(
        X_test,
        feature_dir / "test_features"
    )

    np.save(
        feature_dir / "test_true_labels.npy",
        np.asarray(Y_test)
    )

    np.save(
        feature_dir / "test_predicted_labels.npy",
        np.asarray(Y_pred)
    )

    # ------------------------------------------------
    # 4. SAVE TEST PREDICTIONS
    # ------------------------------------------------

    test_indices = np.flatnonzero(
        df["split"].to_numpy() == "test"
    )

    test_df = df.iloc[test_indices].reset_index(drop=True)

    if len(test_df) != len(Y_test):
        raise ValueError(
            "Test record count does not match test label count."
        )

    prediction_records = []

    for index, row in test_df.iterrows():

        true_genres = [
            mlb.classes_[i]
            for i in np.flatnonzero(Y_test[index])
        ]

        predicted_genres = [
            mlb.classes_[i]
            for i in np.flatnonzero(Y_pred[index])
        ]

        prediction_records.append({
            "movie_id": row["movie_id"],
            "actual_genres": ", ".join(true_genres),
            "predicted_genres": ", ".join(predicted_genres),
            "correct_prediction": (
                np.array_equal(Y_test[index], Y_pred[index])
            )
        })

    pd.DataFrame(prediction_records).to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    # ------------------------------------------------
    # 5. SAVE EVALUATION METRICS
    # ------------------------------------------------

    with open(
        output_dir / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            default=float
        )

    pd.DataFrame([
        {
            "metric": key,
            "value": value
        }
        for key, value in metrics.items()
    ]).to_csv(
        output_dir / "test_metrics.csv",
        index=False
    )

    # ------------------------------------------------
    # 6. SAVE PER-GENRE PERFORMANCE
    # ------------------------------------------------

    from sklearn.metrics import classification_report

    report = classification_report(
        Y_test,
        Y_pred,
        target_names=mlb.classes_,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        output_dir / "per_genre_classification_report.csv"
    )

    # ------------------------------------------------
    # 7. SAVE EXECUTION TIMINGS
    # ------------------------------------------------

    if stage_timings is not None:

        with open(
            output_dir / "execution_timings.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                stage_timings,
                file,
                indent=4,
                default=float
            )

    # ------------------------------------------------
    # 8. SAVE EXPERIMENT SUMMARY
    # ------------------------------------------------

    summary = {
        "experiment": (
            "MCTS-Based Automated Data Preparation, "
            "Alignment and Fusion for Multimodal Datasets"
        ),
        "classifier": "OneVsRest LinearSVC",
        "text_representation": "TF-IDF",
        "image_representation": "HOG + RGB Colour Histogram",
        "fusion_method": "Weighted Feature-Level Concatenation",
        "alignment_method": "Record-Level Movie ID Pairing",
        "training_records": int(
            (df["split"] == "train").sum()
        ),
        "development_records": int(
            (df["split"] == "dev").sum()
        ),
        "test_records": int(
            (df["split"] == "test").sum()
        ),
        "text_feature_shape": list(X_text.shape),
        "image_feature_shape": list(X_image.shape),
        "multimodal_feature_shape": list(X_combined.shape),
        "selected_configuration": configuration,
        "test_metrics": metrics
    }

    with open(
        output_dir / "experiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            default=list
        )

    elapsed = time.perf_counter() - start

    print("\n======================================")
    print("ARTIFACT EXPORT COMPLETED")
    print("======================================")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Export time: {elapsed:.2f} seconds")
    print("\nSaved:")
    print("- Trained classifier")
    print("- TF-IDF vectorizer")
    print("- Genre label encoder")
    print("- Image scaler, if applicable")
    print("- Text, image and fused feature matrices")
    print("- Training and test feature matrices")
    print("- Test predictions")
    print("- Test metrics")
    print("- Per-genre classification report")
    print("- Execution timings")
    print("- Experiment summary")