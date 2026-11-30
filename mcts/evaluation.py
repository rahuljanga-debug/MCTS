"""
Instrumented evaluation module for MCTS-based automated data preparation.

The classifier and feature methodology remain unchanged. This version adds
stage-level timing so the slow part of each candidate evaluation is visible.

Run from the project root:
    python -m mcts.evaluation

Optional environment variable:
    MCTS_CLASSIFIER_N_JOBS=1   (default; conservative and reproducible)
    MCTS_CLASSIFIER_N_JOBS=-1  (use all available CPU cores; benchmark separately)
"""

import os
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack

from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, hamming_loss

from .feature_extraction import extract_features
from .pipeline import validate_configuration
from baseline.baseline import load_dataset


# ---------------------------------------------------------
# 1. DEFAULT SETTINGS
# ---------------------------------------------------------

CACHE_DIR = Path("mcts/outputs/cache")

CLASSIFIER_C = 1.0
RANDOM_STATE = 42
MAX_ITER = 5000

# Keep 1 as the default so the first profiling run measures the same
# conservative execution mode. Change via environment variable only
# after collecting the baseline timings.
CLASSIFIER_N_JOBS = int(os.getenv("MCTS_CLASSIFIER_N_JOBS", "1"))


# ---------------------------------------------------------
# 2. TIMING HELPERS
# ---------------------------------------------------------

def print_timing_summary(stage_timings):
    """Print stage durations in descending order."""

    print("\n" + "=" * 54)
    print("STAGE-BY-STAGE RUNTIME")
    print("=" * 54)

    total = sum(stage_timings.values())

    for stage, seconds in sorted(
        stage_timings.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        percentage = (seconds / total * 100.0) if total else 0.0
        print(
            f"{stage:<32} {seconds:>10.2f} sec "
            f"({percentage:>5.1f}%)"
        )

    print("-" * 54)
    print(f"{'Total measured stages':<32} {total:>10.2f} sec")
    print("=" * 54)


# ---------------------------------------------------------
# 3. LOAD TRAINING AND DEVELOPMENT DATA
# ---------------------------------------------------------

def load_evaluation_dataset():
    """
    Load only train and dev records.

    The test split must not be loaded or used during MCTS search.
    """

    print("\nLoading training and development datasets...")
    start = time.perf_counter()

    # The updated baseline loader supports selecting splits.
    df = load_dataset(splits=("train", "dev"))

    df = df[df["split"].isin(["train", "dev"])].copy()
    df = df.reset_index(drop=True)

    # Explicit leakage guard.
    unexpected = set(df["split"].unique()) - {"train", "dev"}
    if unexpected:
        raise ValueError(
            f"Unexpected split(s) in MCTS evaluation data: {unexpected}"
        )

    train_count = int((df["split"] == "train").sum())
    dev_count = int((df["split"] == "dev").sum())

    if train_count == 0 or dev_count == 0:
        raise ValueError(
            "Both training and development records must be present."
        )

    elapsed = time.perf_counter() - start

    print("\nDataset loading completed.")
    print(df["split"].value_counts())
    print(f"\nTraining records     : {train_count}")
    print(f"Development records  : {dev_count}")
    print(f"Total evaluation rows: {len(df)}")
    print(f"Dataset loading time : {elapsed:.2f} seconds")

    return df, elapsed


# ---------------------------------------------------------
# 4. ENCODE MULTI-LABEL TARGETS
# ---------------------------------------------------------

def encode_targets(df):
    """
    Fit genre encoding on training labels only, then transform dev labels.
    """

    train_indices = np.flatnonzero(
        df["split"].to_numpy() == "train"
    )
    dev_indices = np.flatnonzero(
        df["split"].to_numpy() == "dev"
    )

    train_genres = df.iloc[train_indices]["genres"].tolist()
    dev_genres = df.iloc[dev_indices]["genres"].tolist()

    mlb = MultiLabelBinarizer()
    Y_train = mlb.fit_transform(train_genres)
    Y_dev = mlb.transform(dev_genres)

    Y = np.zeros(
        (len(df), len(mlb.classes_)),
        dtype=np.uint8
    )
    Y[train_indices] = Y_train
    Y[dev_indices] = Y_dev

    print(f"\nNumber of target genres: {len(mlb.classes_)}")

    return Y, mlb, train_indices, dev_indices


# ---------------------------------------------------------
# 5. PREPARE IMAGE FEATURES
# ---------------------------------------------------------

def prepare_image_features(
    X_image,
    train_indices,
    image_normalization
):
    """
    Fit normalization on training rows only to prevent leakage.
    """

    if image_normalization == "standard":
        print("\nApplying image feature standardization...")

        scaler = StandardScaler(with_mean=False)
        scaler.fit(X_image[train_indices])
        X_image = scaler.transform(X_image)

    elif image_normalization == "none":
        print("\nNo image standardization selected.")
        scaler = None

    else:
        raise ValueError(
            f"Unsupported image normalization: {image_normalization}"
        )

    X_image = csr_matrix(X_image, dtype=np.float32)
    return X_image, scaler


# ---------------------------------------------------------
# 6. COMBINE TEXT AND IMAGE FEATURES
# ---------------------------------------------------------

def combine_features(
    X_text,
    X_image,
    text_weight,
    image_weight
):
    """Apply modality weights and concatenate feature matrices."""

    print("\nApplying modality weights...")

    X_text_weighted = X_text * text_weight
    X_image_weighted = X_image * image_weight

    print("Combining text and image features...")

    X_combined = hstack(
        [X_text_weighted, X_image_weighted],
        format="csr",
        dtype=np.float32
    )

    print(f"Combined feature shape: {X_combined.shape}")
    return X_combined


# ---------------------------------------------------------
# 7. TRAIN CLASSIFIER
# ---------------------------------------------------------

def train_classifier(X_train, Y_train):
    """
    Train the fixed One-vs-Rest LinearSVC classifier.

    MCTS changes data-preparation settings, not the classifier.
    """

    print("\nTraining One-vs-Rest LinearSVC...")
    print(f"Classifier parallel jobs: {CLASSIFIER_N_JOBS}")

    classifier = OneVsRestClassifier(
        LinearSVC(
            C=CLASSIFIER_C,
            random_state=RANDOM_STATE,
            max_iter=MAX_ITER
        ),
        n_jobs=CLASSIFIER_N_JOBS
    )

    start = time.perf_counter()
    classifier.fit(X_train, Y_train)
    elapsed = time.perf_counter() - start

    print(f"Classifier training completed in {elapsed:.2f} seconds.")

    # Report iteration counts to help identify convergence problems.
    iteration_counts = []
    for estimator in getattr(classifier, "estimators_", []):
        n_iter = getattr(estimator, "n_iter_", None)
        if n_iter is not None:
            iteration_counts.append(int(np.max(np.atleast_1d(n_iter))))

    if iteration_counts:
        print(
            "LinearSVC iterations: "
            f"min={min(iteration_counts)}, "
            f"median={int(np.median(iteration_counts))}, "
            f"max={max(iteration_counts)}"
        )
        maxed_out = sum(value >= MAX_ITER for value in iteration_counts)
        if maxed_out:
            print(
                f"WARNING: {maxed_out}/{len(iteration_counts)} "
                f"genre classifiers reached max_iter={MAX_ITER}."
            )

    return classifier, elapsed


# ---------------------------------------------------------
# 8. EVALUATE DEVELOPMENT PERFORMANCE
# ---------------------------------------------------------

def evaluate_predictions(classifier, X_dev, Y_dev):
    """Measure prediction time separately from metric calculation."""

    print("\nPredicting development labels...")

    prediction_start = time.perf_counter()
    Y_pred = classifier.predict(X_dev)
    prediction_seconds = time.perf_counter() - prediction_start

    metric_start = time.perf_counter()

    macro_f1 = f1_score(
        Y_dev, Y_pred, average="macro", zero_division=0
    )
    micro_f1 = f1_score(
        Y_dev, Y_pred, average="micro", zero_division=0
    )
    h_loss = hamming_loss(Y_dev, Y_pred)

    metric_seconds = time.perf_counter() - metric_start

    print("\n--------------------------------------")
    print("DEVELOPMENT SET EVALUATION")
    print("--------------------------------------")
    print(f"Macro F1     : {macro_f1:.6f}")
    print(f"Micro F1     : {micro_f1:.6f}")
    print(f"Hamming Loss : {h_loss:.6f}")
    print("--------------------------------------")
    print(f"Prediction time: {prediction_seconds:.2f} seconds")
    print(f"Metric time    : {metric_seconds:.2f} seconds")

    metrics = {
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "hamming_loss": float(h_loss)
    }

    return metrics, prediction_seconds, metric_seconds


# ---------------------------------------------------------
# 9. EVALUATE ONE MCTS CONFIGURATION
# ---------------------------------------------------------

def evaluate_configuration(
    df,
    configuration,
    cache_dir=CACHE_DIR,
    return_details=False
):
    """
    Evaluate one candidate configuration.

    The development Macro F1 is the MCTS reward.
    The test split is rejected if accidentally passed.
    """

    total_start = time.perf_counter()
    stage_timings = {}

    print("\n======================================")
    print("EVALUATING MCTS CONFIGURATION")
    print("======================================")

    validate_configuration(configuration)

    # Strict test leakage guard.
    splits = set(df["split"].unique())
    if "test" in splits or not splits.issubset({"train", "dev"}):
        raise ValueError(
            "MCTS evaluation accepts train/dev records only. "
            f"Received splits: {sorted(splits)}"
        )

    # STEP 1: Encode target labels.
    stage_start = time.perf_counter()
    Y, mlb, train_indices, dev_indices = encode_targets(df)
    stage_timings["Target encoding"] = (
        time.perf_counter() - stage_start
    )

    # STEP 2: Load/extract cached text and image features.
    print("\nExtracting features...")
    stage_start = time.perf_counter()

    X_text, X_image, vectorizer = extract_features(
        df,
        configuration,
        cache_dir
    )

    stage_timings["Feature extraction/cache loading"] = (
        time.perf_counter() - stage_start
    )

    print(f"Text feature shape : {X_text.shape}")
    print(f"Image feature shape: {X_image.shape}")

    # STEP 3: Normalize image features if selected.
    stage_start = time.perf_counter()

    X_image, scaler = prepare_image_features(
        X_image,
        train_indices,
        configuration["image_normalization"]
    )

    stage_timings["Image normalization/conversion"] = (
        time.perf_counter() - stage_start
    )

    # STEP 4: Weight and combine modalities.
    stage_start = time.perf_counter()

    X_combined = combine_features(
        X_text,
        X_image,
        configuration["text_weight"],
        configuration["image_weight"]
    )

    stage_timings["Weighting and feature combination"] = (
        time.perf_counter() - stage_start
    )

    # STEP 5: Slice train/dev rows.
    stage_start = time.perf_counter()

    X_train = X_combined[train_indices]
    X_dev = X_combined[dev_indices]
    Y_train = Y[train_indices]
    Y_dev = Y[dev_indices]

    stage_timings["Train/dev matrix slicing"] = (
        time.perf_counter() - stage_start
    )

    print(f"\nTraining feature shape: {X_train.shape}")
    print(f"Development feature shape: {X_dev.shape}")

    # STEP 6: Train classifier.
    classifier, training_seconds = train_classifier(
        X_train,
        Y_train
    )
    stage_timings["LinearSVC training"] = training_seconds

    # STEP 7: Predict and calculate metrics.
    metrics, prediction_seconds, metric_seconds = evaluate_predictions(
        classifier,
        X_dev,
        Y_dev
    )
    stage_timings["Development prediction"] = prediction_seconds
    stage_timings["Metric calculation"] = metric_seconds

    elapsed_time = time.perf_counter() - total_start

    print_timing_summary(stage_timings)
    print(f"\nTotal evaluation runtime: {elapsed_time:.2f} seconds")
    print("\nConfiguration evaluation completed.")

    reward = metrics["macro_f1"]

    if return_details:
        return {
            "reward": reward,
            "macro_f1": metrics["macro_f1"],
            "micro_f1": metrics["micro_f1"],
            "hamming_loss": metrics["hamming_loss"],
            "runtime_seconds": elapsed_time,
            "number_of_genres": len(mlb.classes_),
            "configuration": configuration,
            "stage_timings": stage_timings
        }

    return reward


# ---------------------------------------------------------
# 10. SMOKE TEST
# ---------------------------------------------------------

def main():
    print("\nMCTS EVALUATION MODULE - PERFORMANCE PROFILE")

    df, dataset_loading_seconds = load_evaluation_dataset()

    from .pipeline import get_default_configuration
    configuration = get_default_configuration()

    print("\nTesting default configuration...")

    results = evaluate_configuration(
        df=df,
        configuration=configuration,
        cache_dir=CACHE_DIR,
        return_details=True
    )

    print("\n======================================")
    print("EVALUATION PROFILE SUMMARY")
    print("======================================")
    print(f"Dataset loading : {dataset_loading_seconds:.2f} seconds")
    print(f"Evaluation time : {results['runtime_seconds']:.2f} seconds")
    print(f"Macro F1        : {results['macro_f1']:.6f}")
    print(f"Micro F1        : {results['micro_f1']:.6f}")
    print(f"Hamming Loss    : {results['hamming_loss']:.6f}")
    print("\nSUCCESS: Profiling run completed.")


if __name__ == "__main__":
    main()
