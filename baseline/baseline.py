import argparse
import hashlib
import json
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

from skimage.feature import hog
from skimage.color import rgb2gray

from scipy.sparse import csr_matrix, hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    hamming_loss
)

from joblib import dump


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(r"D:\Downloads\mmimdb\mmimdb")

DATASET_DIR = ROOT / "dataset"

MANIFEST_PATH = (
    ROOT / "audit_reports_v2" / "usable_records.csv"
)

OUTPUT_DIR = Path(
    r"D:\Downloads\mmimdb\baseline\outputs"
)

CACHE_DIR = OUTPUT_DIR / "cache"

EXCLUDED_GENRES = {
    "Adult",
    "Reality-TV",
    "Talk-Show"
}

# Image configuration
IMAGE_SIZE = (64, 64)

HOG_ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)

COLOUR_BINS = 8

RANDOM_STATE = 42

# Text configuration
MAX_TEXT_FEATURES = 10000

# Classifier configuration
SVM_C = 1.0
SVM_MAX_ITER = 5000

# Keep this at 1 to avoid parallel memory consumption.
N_JOBS = 1


# ==================================================
# 2. LOAD DATASET
# ==================================================

def load_dataset(limit_per_split=None, splits=None):

    print("\nLoading usable records...")

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"movie_id": str}
    )

    records = []

    requested_splits = ["train", "dev", "test"] if splits is None else list(splits)
    invalid_splits = set(requested_splits) - {"train", "dev", "test"}
    if invalid_splits:
        raise ValueError(f"Unsupported split names: {sorted(invalid_splits)}")

    for split in requested_splits:

        split_data = manifest[
            manifest["split"] == split
        ].copy()

        # Used only for software smoke testing.
        if limit_per_split is not None:

            split_data = split_data.head(
                limit_per_split
            )

        for _, row in tqdm(
            split_data.iterrows(),
            total=len(split_data),
            desc=f"Loading {split}"
        ):

            movie_id = str(row["movie_id"])

            json_path = (
                DATASET_DIR / f"{movie_id}.json"
            )

            if not json_path.exists():

                raise FileNotFoundError(
                    json_path
                )

            image_path = None

            for extension in [
                ".jpeg",
                ".jpg",
                ".png"
            ]:

                candidate = (
                    DATASET_DIR /
                    f"{movie_id}{extension}"
                )

                if candidate.exists():

                    image_path = candidate
                    break

            if image_path is None:

                raise FileNotFoundError(
                    f"Image missing for {movie_id}"
                )

            with open(
                json_path,
                "r",
                encoding="utf-8"
            ) as file:

                movie = json.load(file)

            # Extract plot.
            plot = movie.get("plot", "")

            if isinstance(plot, list):

                plot = " ".join(
                    str(item) for item in plot
                )

            plot = str(plot).strip()

            # Extract genre labels.
            genres = movie.get("genres", [])

            genres = [
                genre
                for genre in genres
                if genre not in EXCLUDED_GENRES
            ]

            if not plot or not genres:
                continue

            records.append({

                "movie_id": movie_id,

                "split": split,

                "plot": plot,

                "genres": genres,

                "image_path": str(image_path)

            })

    df = pd.DataFrame(records)

    if df.empty:

        raise ValueError(
            "No usable records were loaded."
        )

    print("\nDataset loading completed.")

    print(
        df["split"].value_counts()
    )

    print(
        "\nTotal usable records:",
        len(df)
    )

    print(
        "Unique genres:",
        len({
            genre
            for labels in df["genres"]
            for genre in labels
        })
    )

    return df


# ==================================================
# 3. MULTI-LABEL TARGET ENCODING
# ==================================================

def encode_targets(df):

    train_mask = (
        df["split"].values == "train"
    )

    # Learn label vocabulary from training records only.
    train_genres = sorted({

        genre

        for labels in df.loc[
            train_mask, "genres"
        ]

        for genre in labels

    })

    mlb = MultiLabelBinarizer(
        classes=train_genres
    )

    mlb.fit([train_genres])

    Y = mlb.transform(
        df["genres"]
    )

    # Report labels that cannot be learned
    # because they do not occur in training.
    unseen_labels = sorted({

        genre

        for labels in df["genres"]

        for genre in labels

        if genre not in train_genres

    })

    if unseen_labels:

        print(
            "\nLabels absent from training:",
            unseen_labels
        )

    print("\nTarget genres:")

    print(mlb.classes_)

    print(
        "Target matrix shape:",
        Y.shape
    )

    return Y, mlb


# ==================================================
# 4. TEXT FEATURE EXTRACTION
# ==================================================

def extract_text_features(df):

    print("\nExtracting TF-IDF features...")

    train_mask = (
        df["split"].values == "train"
    )

    vectorizer = TfidfVectorizer(

        max_features=MAX_TEXT_FEATURES,

        stop_words="english",

        ngram_range=(1, 2),

        min_df=2,

        dtype=np.float32

    )

    # Fit only on training text.
    vectorizer.fit(
        df.loc[train_mask, "plot"]
    )

    # Transform all splits using the fitted vectorizer.
    X_all = vectorizer.transform(
        df["plot"]
    )

    print(
        "Text feature shape:",
        X_all.shape
    )

    return X_all, vectorizer


# ==================================================
# 5. IMAGE FEATURE EXTRACTION
# ==================================================

def extract_single_image_features(image_path):

    with Image.open(image_path) as image:

        # JPEG draft can reduce decoding memory
        # for large JPEG images.
        image.draft(
            "RGB",
            IMAGE_SIZE
        )

        image = image.convert("RGB")

        # Resize before feature extraction.
        image.thumbnail(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        # Ensure fixed dimensions.
        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

    # ----------------------------------------------
    # HOG FEATURES
    # ----------------------------------------------

    gray = rgb2gray(image_array)

    hog_features = hog(

        gray,

        orientations=HOG_ORIENTATIONS,

        pixels_per_cell=PIXELS_PER_CELL,

        cells_per_block=CELLS_PER_BLOCK,

        block_norm="L2-Hys",

        feature_vector=True

    )

    # ----------------------------------------------
    # RGB COLOUR HISTOGRAM
    # ----------------------------------------------

    colour_features = []

    for channel in range(3):

        histogram, _ = np.histogram(

            image_array[:, :, channel],

            bins=COLOUR_BINS,

            range=(0, 1),

            density=True

        )

        colour_features.extend(
            histogram
        )

    # ----------------------------------------------
    # COMBINE FEATURES
    # ----------------------------------------------

    combined_features = np.concatenate([

        hog_features,

        np.asarray(
            colour_features,
            dtype=np.float32
        )

    ])

    return combined_features.astype(
        np.float32
    )


# ==================================================
# 6. IMAGE FEATURE CACHE
# ==================================================

def get_image_cache_path(df):

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ids = df["movie_id"].astype(
        str
    ).tolist()

    # Include feature configuration in cache identity.
    cache_config = {

        "movie_ids": ids,

        "image_size": IMAGE_SIZE,

        "hog_orientations": HOG_ORIENTATIONS,

        "pixels_per_cell": PIXELS_PER_CELL,

        "cells_per_block": CELLS_PER_BLOCK,

        "colour_bins": COLOUR_BINS

    }

    config_string = json.dumps(
        cache_config,
        sort_keys=True
    )

    id_hash = hashlib.sha256(
        config_string.encode("utf-8")
    ).hexdigest()[:20]

    return (
        CACHE_DIR /
        f"image_features_{id_hash}.npy"
    )


# ==================================================
# 7. EXTRACT ALL IMAGE FEATURES
# ==================================================

def extract_image_features(df):

    print("\nExtracting image features...")

    cache_path = get_image_cache_path(df)

    # ----------------------------------------------
    # LOAD CACHE IF VALID
    # ----------------------------------------------

    if cache_path.exists():

        print(
            "Loading cached image features..."
        )

        features = np.load(
            cache_path,
            mmap_mode="r"
        )

        if (
            features.shape[0] == len(df)
            and features.dtype == np.float32
        ):

            print(
                "Cached image feature shape:",
                features.shape
            )

            return features

        print(
            "Cache validation failed. Recomputing."
        )

    # ----------------------------------------------
    # EXTRACT FIRST IMAGE TO DETERMINE DIMENSIONS
    # ----------------------------------------------

    first_features = extract_single_image_features(
        df.iloc[0]["image_path"]
    )

    feature_count = len(first_features)

    print(
        "Features per image:",
        feature_count
    )

    # Preallocate instead of storing a large
    # Python list of individual feature arrays.
    feature_array = np.lib.format.open_memmap(

        cache_path,

        mode="w+",

        dtype=np.float32,

        shape=(len(df), feature_count)

    )

    feature_array[0] = first_features

    # ----------------------------------------------
    # EXTRACT REMAINING IMAGES
    # ----------------------------------------------

    for index in tqdm(

        range(1, len(df)),

        desc="Processing posters"

    ):

        image_path = df.iloc[
            index
        ]["image_path"]

        try:

            features = extract_single_image_features(
                image_path
            )

            feature_array[index] = features

        except Exception as error:

            raise RuntimeError(
                f"Failed to process image: {image_path}"
            ) from error

    feature_array.flush()

    print(
        "Image feature shape:",
        feature_array.shape
    )

    return feature_array


# ==================================================
# 8. EVALUATION
# ==================================================

def evaluate_model(

    model,

    X,

    Y,

    indices,

    genre_names,

    split_name,

    experiment_name

):

    predictions = model.predict(
        X[indices]
    )

    actual = Y[indices]

    print(
        f"\n{experiment_name} - {split_name} results"
    )

    metrics = {

        "experiment": experiment_name,

        "split": split_name,

        "macro_f1": f1_score(

            actual,

            predictions,

            average="macro",

            zero_division=0

        ),

        "micro_f1": f1_score(

            actual,

            predictions,

            average="micro",

            zero_division=0

        ),

        "macro_precision": precision_score(

            actual,

            predictions,

            average="macro",

            zero_division=0

        ),

        "macro_recall": recall_score(

            actual,

            predictions,

            average="macro",

            zero_division=0

        ),

        "hamming_loss": hamming_loss(

            actual,

            predictions

        )

    }

    for name, value in metrics.items():

        if isinstance(value, (float, np.floating)):

            print(
                f"{name}: {value:.4f}"
            )

    per_label_f1 = f1_score(

        actual,

        predictions,

        average=None,

        zero_division=0

    )

    per_label_support = actual.sum(
        axis=0
    )

    label_results = pd.DataFrame({

        "genre": genre_names,

        "support": per_label_support,

        "f1_score": per_label_f1

    })

    return metrics, label_results


# ==================================================
# 9. SAVE RESULTS INCREMENTALLY
# ==================================================

def save_results(results, label_results):

    if results:

        pd.DataFrame(results).to_csv(

            OUTPUT_DIR / "baseline_metrics.csv",

            index=False

        )

    if label_results:

        pd.concat(

            label_results,

            ignore_index=True

        ).to_csv(

            OUTPUT_DIR / "per_genre_results.csv",

            index=False

        )


# ==================================================
# 10. TRAIN AND EVALUATE EXPERIMENT
# ==================================================

def run_experiment(

    name,

    X,

    Y,

    train_indices,

    dev_indices,

    test_indices,

    genre_names,

    results,

    label_results

):

    print("\n" + "=" * 55)

    print("EXPERIMENT:", name)

    print("=" * 55)

    # Sequential training avoids multiple
    # worker processes and large memory copies.
    model = OneVsRestClassifier(

        LinearSVC(

            C=SVM_C,

            random_state=RANDOM_STATE,

            max_iter=SVM_MAX_ITER

        ),

        n_jobs=N_JOBS

    )

    print("\nTraining model...")

    model.fit(

        X[train_indices],

        Y[train_indices]

    )

    # ----------------------------------------------
    # DEVELOPMENT EVALUATION
    # ----------------------------------------------

    dev_metrics, _ = evaluate_model(

        model,

        X,

        Y,

        dev_indices,

        genre_names,

        "dev",

        name

    )

    results.append(dev_metrics)

    # ----------------------------------------------
    # TEST EVALUATION
    # ----------------------------------------------

    test_metrics, test_labels = evaluate_model(

        model,

        X,

        Y,

        test_indices,

        genre_names,

        "test",

        name

    )

    results.append(test_metrics)

    label_results.append(

        test_labels.assign(
            experiment=name
        )

    )

    # ----------------------------------------------
    # SAVE MODEL
    # ----------------------------------------------

    dump(

        model,

        OUTPUT_DIR / f"{name}_model.joblib"

    )

    # Save immediately after each experiment.
    save_results(
        results,
        label_results
    )

    print(
        f"\n{name} experiment completed."
    )

    return model


# ==================================================
# 11. MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Traditional ML multimodal baseline "
            "for MM-IMDb"
        )

    )

    parser.add_argument(

        "--limit-per-split",

        type=int,

        default=None,

        help=(
            "Limit records per split "
            "for smoke testing"
        )

    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    # ----------------------------------------------
    # LOAD DATASET
    # ----------------------------------------------

    df = load_dataset(
        args.limit_per_split
    )

    # ----------------------------------------------
    # TARGET ENCODING
    # ----------------------------------------------

    Y, mlb = encode_targets(df)

    # ----------------------------------------------
    # SPLIT INDICES
    # ----------------------------------------------

    train_indices = np.where(

        df["split"].values == "train"

    )[0]

    dev_indices = np.where(

        df["split"].values == "dev"

    )[0]

    test_indices = np.where(

        df["split"].values == "test"

    )[0]

    print("\nSplit sizes:")

    print(
        "Train:",
        len(train_indices)
    )

    print(
        "Dev:",
        len(dev_indices)
    )

    print(
        "Test:",
        len(test_indices)
    )

    # ----------------------------------------------
    # TEXT FEATURES
    # ----------------------------------------------

    X_text, vectorizer = extract_text_features(
        df
    )

    # ----------------------------------------------
    # IMAGE FEATURES
    # ----------------------------------------------

    X_image = extract_image_features(
        df
    )

    X_image = np.asarray(
        X_image,
        dtype=np.float32
    )

    print(
        "Image feature shape:",
        X_image.shape
    )

    # ----------------------------------------------
    # MULTIMODAL FEATURE FUSION
    # ----------------------------------------------

    print(
        "\nCombining text and image features..."
    )

    # Text is sparse.
    # Image features are converted to sparse
    # only for multimodal concatenation.
    X_image_sparse = csr_matrix(
        X_image,
        dtype=np.float32
    )

    X_multimodal = hstack(

        [

            X_text.astype(np.float32),

            X_image_sparse

        ],

        format="csr",

        dtype=np.float32

    )

    print(
        "Multimodal feature shape:",
        X_multimodal.shape
    )

    # ----------------------------------------------
    # SAVE FEATURE EXTRACTORS
    # ----------------------------------------------

    dump(

        vectorizer,

        OUTPUT_DIR / "tfidf_vectorizer.joblib"

    )

    dump(

        mlb,

        OUTPUT_DIR / "genre_encoder.joblib"

    )

    # ----------------------------------------------
    # EXPERIMENT RESULTS
    # ----------------------------------------------

    results = []

    label_results = []

    # ----------------------------------------------
    # EXPERIMENT 1: TEXT ONLY
    # ----------------------------------------------

    run_experiment(

        "text_only",

        X_text,

        Y,

        train_indices,

        dev_indices,

        test_indices,

        mlb.classes_,

        results,

        label_results

    )

    # ----------------------------------------------
    # EXPERIMENT 2: IMAGE ONLY
    # ----------------------------------------------

    run_experiment(

        "image_only",

        X_image,

        Y,

        train_indices,

        dev_indices,

        test_indices,

        mlb.classes_,

        results,

        label_results

    )

    # ----------------------------------------------
    # EXPERIMENT 3: MULTIMODAL
    # ----------------------------------------------

    run_experiment(

        "multimodal",

        X_multimodal,

        Y,

        train_indices,

        dev_indices,

        test_indices,

        mlb.classes_,

        results,

        label_results

    )

    # ----------------------------------------------
    # FINAL SAVE
    # ----------------------------------------------

    save_results(
        results,
        label_results
    )

    print("\n" + "=" * 55)

    print(
        "ALL BASELINE EXPERIMENTS COMPLETED"
    )

    print("=" * 55)

    print(
        "Results saved in:",
        OUTPUT_DIR
    )


# ==================================================
# 12. EXECUTION
# ==================================================

if __name__ == "__main__":

    main()