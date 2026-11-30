from pathlib import Path

# Import modules from the mcts package.
from .pipeline import get_default_configuration

from .feature_extraction import extract_features

# Import existing dataset loader from baseline.
from baseline.baseline import load_dataset


# ==================================================
# 1. CACHE DIRECTORY
# ==================================================

CACHE_DIR = Path(
    "mcts/outputs/cache"
)


# ==================================================
# 2. MAIN FUNCTION
# ==================================================

def main():

    print("\n======================================")

    print("MCTS FEATURE EXTRACTION TEST")

    print("======================================")

    # ----------------------------------------------
    # LOAD SMALL DATASET
    # ----------------------------------------------

    print("\nLoading small dataset...")

    df = load_dataset(
        limit_per_split=5
    )

    print(
        "\nRecords loaded:",
        len(df)
    )

    # ----------------------------------------------
    # GET DEFAULT CONFIGURATION
    # ----------------------------------------------

    configuration = get_default_configuration()

    print("\nUsing default pipeline configuration:")

    for key, value in configuration.items():

        print(
            f"{key}: {value}"
        )

    # ----------------------------------------------
    # CREATE CACHE DIRECTORY
    # ----------------------------------------------

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # EXTRACT TEXT AND IMAGE FEATURES
    # ----------------------------------------------

    print("\nStarting feature extraction...")

    X_text, X_image, vectorizer = extract_features(

        df,

        configuration,

        CACHE_DIR

    )

    # ----------------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------------

    print("\n======================================")

    print("FEATURE EXTRACTION TEST RESULTS")

    print("======================================")

    print(
        "Dataset records:",
        len(df)
    )

    print(
        "Text feature shape:",
        X_text.shape
    )

    print(
        "Image feature shape:",
        X_image.shape
    )

    print(
        "Text feature type:",
        type(X_text)
    )

    print(
        "Image feature type:",
        type(X_image)
    )

    print(
        "Text data type:",
        X_text.dtype
    )

    print(
        "Image data type:",
        X_image.dtype
    )

    print(
        "TF-IDF vocabulary size:",
        len(vectorizer.vocabulary_)
    )

    print("\nSUCCESS: Both modalities extracted.")

    print("======================================")


# ==================================================
# 3. EXECUTION
# ==================================================

if __name__ == "__main__":

    main()