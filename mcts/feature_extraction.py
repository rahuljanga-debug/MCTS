import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm

from skimage.feature import hog
from skimage.color import rgb2gray

from scipy.sparse import save_npz, load_npz

from sklearn.feature_extraction.text import TfidfVectorizer

from joblib import dump, load


# ==================================================
# 1. CONSTANTS
# ==================================================

CELLS_PER_BLOCK = (2, 2)

BLOCK_NORM = "L2-Hys"

MIN_DF = 2


# ==================================================
# 2. DATASET FINGERPRINT
# ==================================================

def get_dataset_fingerprint(df):
    """Fingerprint record order, splits, plot text and image file metadata.

    Image contents are not read into memory for fingerprinting. File size and
    nanosecond modification time detect ordinary image replacement/updates.
    """
    required = {"movie_id", "split", "plot", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cannot fingerprint dataset; missing columns: {sorted(missing)}")

    digest = hashlib.sha256()
    for row in df[["movie_id", "split", "plot", "image_path"]].itertuples(index=False, name=None):
        movie_id, split, plot, image_path = row
        path = Path(str(image_path))
        if not path.exists():
            raise FileNotFoundError(f"Image file missing during fingerprinting: {path}")
        stat = path.stat()
        item = {
            "movie_id": str(movie_id),
            "split": str(split),
            "plot_sha256": hashlib.sha256(str(plot).encode("utf-8")).hexdigest(),
            "image_path": str(path.resolve()),
            "image_size_bytes": stat.st_size,
            "image_mtime_ns": stat.st_mtime_ns,
        }
        digest.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:24]


# ==================================================
# 3. CACHE IDENTIFIER
# ==================================================

def get_cache_id(df, configuration, modality):

    dataset_id = get_dataset_fingerprint(df)

    if modality == "text":

        cache_configuration = {

            "lowercase": configuration["lowercase"],

            "stop_words": configuration["stop_words"],

            "ngram_range": configuration["ngram_range"],

            "max_text_features":
                configuration["max_text_features"],

            "min_df": MIN_DF

        }

    elif modality == "image":

        cache_configuration = {

            "image_size": configuration["image_size"],

            "hog_orientations":
                configuration["hog_orientations"],

            "pixels_per_cell":
                configuration["pixels_per_cell"],

            "cells_per_block": CELLS_PER_BLOCK,

            "colour_bins": configuration["colour_bins"],

            "block_norm": BLOCK_NORM

        }

    else:

        raise ValueError(
            "Modality must be either text or image."
        )

    cache_information = {

        "dataset_id": dataset_id,

        "modality": modality,

        "configuration": cache_configuration

    }

    serialized = json.dumps(
        cache_information,
        sort_keys=True,
        default=list
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:20]


# ==================================================
# 4. TEXT FEATURE EXTRACTION
# ==================================================

def extract_text_features(
    df,
    configuration,
    cache_dir
):

    print("\nExtracting TF-IDF text features...")

    cache_id = get_cache_id(
        df,
        configuration,
        "text"
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_path = (
        cache_dir /
        f"text_features_{cache_id}.npz"
    )

    vectorizer_path = (
        cache_dir /
        f"text_vectorizer_{cache_id}.joblib"
    )

    metadata_path = (
        cache_dir /
        f"text_metadata_{cache_id}.json"
    )

    # ----------------------------------------------
    # LOAD EXISTING CACHE
    # ----------------------------------------------

    if (
        feature_path.exists()
        and vectorizer_path.exists()
        and metadata_path.exists()
    ):

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        expected_dataset_id = get_dataset_fingerprint(df)
        valid_metadata = (
            metadata.get("record_count") == len(df)
            and metadata.get("dataset_id") == expected_dataset_id
            and metadata.get("cache_id") == cache_id
        )

        if valid_metadata:
            print("Loading cached text features...")
            X_text = load_npz(feature_path)
            vectorizer = load(vectorizer_path)

            if (
                X_text.shape[0] == len(df)
                and X_text.shape[1] == metadata.get("feature_count")
                and X_text.dtype == np.float32
            ):

                print(
                    "Cached text feature shape:",
                    X_text.shape
                )

                return X_text, vectorizer

    # ----------------------------------------------
    # CREATE TF-IDF VECTORIZER
    # ----------------------------------------------

    train_mask = (
        df["split"].values == "train"
    )

    vectorizer = TfidfVectorizer(

        lowercase=configuration["lowercase"],

        stop_words=configuration["stop_words"],

        ngram_range=tuple(
            configuration["ngram_range"]
        ),

        max_features=configuration["max_text_features"],

        min_df=MIN_DF,

        dtype=np.float32

    )

    # Fit only on training text to avoid data leakage.
    vectorizer.fit(
        df.loc[train_mask, "plot"]
    )

    # Transform train, development and test text.
    X_text = vectorizer.transform(
        df["plot"]
    )

    X_text = X_text.astype(
        np.float32
    )

    print(
        "Text feature shape:",
        X_text.shape
    )

    # ----------------------------------------------
    # SAVE CACHE
    # ----------------------------------------------

    save_npz(
        feature_path,
        X_text
    )

    dump(
        vectorizer,
        vectorizer_path
    )

    metadata = {

        "record_count": len(df),

        "feature_count": X_text.shape[1],

        "dataset_id": get_dataset_fingerprint(df),

        "cache_id": cache_id

    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    return X_text, vectorizer


# ==================================================
# 5. SINGLE IMAGE FEATURE EXTRACTION
# ==================================================

def extract_single_image_features(
    image_path,
    configuration
):

    image_size = tuple(
        configuration["image_size"]
    )

    # ----------------------------------------------
    # LOAD AND RESIZE IMAGE
    # ----------------------------------------------

    with Image.open(image_path) as image:

        # Reduce decoding memory for large JPEG files.
        image.draft(
            "RGB",
            image_size
        )

        image = image.convert("RGB")

        image.thumbnail(
            image_size,
            Image.Resampling.LANCZOS
        )

        image = image.resize(
            image_size,
            Image.Resampling.LANCZOS
        )

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

    # ----------------------------------------------
    # HOG FEATURES
    # ----------------------------------------------

    gray_image = rgb2gray(
        image_array
    )

    hog_features = hog(

        gray_image,

        orientations=configuration["hog_orientations"],

        pixels_per_cell=tuple(
            configuration["pixels_per_cell"]
        ),

        cells_per_block=CELLS_PER_BLOCK,

        block_norm=BLOCK_NORM,

        feature_vector=True

    )

    # ----------------------------------------------
    # RGB COLOUR HISTOGRAM
    # ----------------------------------------------

    colour_features = []

    colour_bins = configuration["colour_bins"]

    for channel in range(3):

        histogram, _ = np.histogram(

            image_array[:, :, channel],

            bins=colour_bins,

            range=(0, 1),

            density=True

        )

        colour_features.extend(
            histogram
        )

    # ----------------------------------------------
    # COMBINE IMAGE FEATURES
    # ----------------------------------------------

    combined_features = np.concatenate([

        hog_features.astype(np.float32),

        np.asarray(
            colour_features,
            dtype=np.float32
        )

    ])

    return combined_features.astype(
        np.float32
    )


# ==================================================
# 6. IMAGE FEATURE EXTRACTION WITH CACHE
# ==================================================

def extract_image_features(
    df,
    configuration,
    cache_dir
):

    print("\nExtracting image features...")

    cache_id = get_cache_id(
        df,
        configuration,
        "image"
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_path = (
        cache_dir /
        f"image_features_{cache_id}.npy"
    )

    metadata_path = (
        cache_dir /
        f"image_metadata_{cache_id}.json"
    )

    # ----------------------------------------------
    # LOAD EXISTING CACHE
    # ----------------------------------------------

    if (
        feature_path.exists()
        and metadata_path.exists()
    ):

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        expected_dataset_id = get_dataset_fingerprint(df)
        valid_metadata = (
            metadata.get("record_count") == len(df)
            and metadata.get("dataset_id") == expected_dataset_id
            and metadata.get("cache_id") == cache_id
        )

        if valid_metadata:
            features = np.load(feature_path, mmap_mode="r")

            if (
                features.ndim == 2
                and features.shape[0] == len(df)
                and features.shape[1] == metadata.get("feature_count")
                and features.dtype == np.float32
            ):

                print(
                    "Loading cached image features..."
                )

                print(
                    "Image feature shape:",
                    features.shape
                )

                return features

    # ----------------------------------------------
    # EXTRACT FIRST IMAGE
    # ----------------------------------------------

    first_image_path = df.iloc[0]["image_path"]

    first_features = extract_single_image_features(

        first_image_path,

        configuration

    )

    feature_count = len(
        first_features
    )

    print(
        "Features per image:",
        feature_count
    )

    # ----------------------------------------------
    # PREALLOCATE FEATURE MATRIX
    # ----------------------------------------------

    feature_array = np.lib.format.open_memmap(

        feature_path,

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

        desc="Processing movie posters"

    ):

        image_path = df.iloc[index]["image_path"]

        try:

            image_features = extract_single_image_features(

                image_path,

                configuration

            )

            feature_array[index] = image_features

        except Exception as error:

            raise RuntimeError(

                f"Failed to process image: {image_path}"

            ) from error

    feature_array.flush()

    # ----------------------------------------------
    # SAVE METADATA
    # ----------------------------------------------

    metadata = {

        "record_count": len(df),

        "feature_count": feature_count,

        "dataset_id": get_dataset_fingerprint(df),

        "cache_id": cache_id,

        "dtype": "float32"

    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(
        "Image feature shape:",
        feature_array.shape
    )

    return feature_array


# ==================================================
# 7. EXTRACT BOTH MODALITIES
# ==================================================

def extract_features(
    df,
    configuration,
    cache_dir
):

    required_columns = {

        "movie_id",

        "split",

        "plot",

        "image_path"

    }

    missing_columns = (
        required_columns -
        set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    if len(df) == 0:

        raise ValueError(
            "Dataset is empty."
        )

    # ----------------------------------------------
    # TEXT FEATURES
    # ----------------------------------------------

    X_text, vectorizer = extract_text_features(

        df,

        configuration,

        cache_dir

    )

    # ----------------------------------------------
    # IMAGE FEATURES
    # ----------------------------------------------

    X_image = extract_image_features(

        df,

        configuration,

        cache_dir

    )

    print("\nBoth modalities extracted successfully.")

    return X_text, X_image, vectorizer