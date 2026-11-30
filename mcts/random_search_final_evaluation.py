"""
Final evaluation using the best Random Search configuration.

The existing MCTS final_evaluation.py is reused.

Important:
1. Random Search configuration is fixed before test evaluation.
2. TF-IDF is fitted using training data only.
3. Image scaler is fitted using training image features only.
4. Classifier is trained using training records only.
5. Test data is used only for final evaluation.
6. MCTS output files are not overwritten.

Run:
    python -m mcts.random_search_final_evaluation
"""

import json

from pathlib import Path

from mcts import final_evaluation as base
from mcts import pipeline


# =========================================================
# 1. RANDOM SEARCH BEST CONFIGURATION
# =========================================================

BEST_CONFIG = {

    "lowercase": True,

    "stop_words": "english",

    "ngram_range": (1, 1),

    "max_text_features": 5000,

    "image_size": (96, 96),

    "hog_orientations": 12,

    "pixels_per_cell": (16, 16),

    "colour_bins": 16,

    "image_normalization": "none",

    "text_weight": 1.0,

    "image_weight": 0.5
}


EXPECTED_CONFIG_ID = (
    "270062fd95e8c42f0cc1"
)


BEST_DEVELOPMENT_MACRO_F1 = 0.45141014464050344


# =========================================================
# 2. OUTPUT DIRECTORY
# =========================================================

OUTPUT_DIR = Path(
    "final_research_outputs/random_search"
)

CONFIG_DIR = OUTPUT_DIR / "configuration"

PREPROCESS_DIR = OUTPUT_DIR / "preprocessing"

MODEL_DIR = OUTPUT_DIR / "models"

EVALUATION_DIR = OUTPUT_DIR / "evaluation"

EXECUTION_DIR = OUTPUT_DIR / "execution"


# =========================================================
# 3. CREATE OUTPUT DIRECTORIES
# =========================================================

def create_directories():

    directories = [

        CONFIG_DIR,

        PREPROCESS_DIR / "text_features",

        PREPROCESS_DIR / "image_features",

        PREPROCESS_DIR / "fused_features",

        MODEL_DIR,

        EVALUATION_DIR,

        EXECUTION_DIR

    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    print("\nRandom Search output directories created.")


# =========================================================
# 4. SAVE RANDOM SEARCH CONFIGURATION
# =========================================================

def save_random_search_configuration():

    pipeline.validate_configuration(
        BEST_CONFIG
    )

    config_id = pipeline.get_configuration_id(
        BEST_CONFIG
    )

    if config_id != EXPECTED_CONFIG_ID:

        raise ValueError(

            "Random Search configuration ID mismatch!\n"

            f"Expected: {EXPECTED_CONFIG_ID}\n"

            f"Actual: {config_id}"

        )

    configuration_data = {

        "configuration_id": config_id,

        "algorithm": "Random Search",

        "selection_metric": "Development Macro F1",

        "best_development_macro_f1":
            BEST_DEVELOPMENT_MACRO_F1,

        "configuration": BEST_CONFIG

    }

    output_path = (
        CONFIG_DIR
        / "best_configuration.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration_data,
            file,
            indent=4,
            default=list
        )

    print("\nRandom Search configuration saved.")

    print("Configuration ID:", config_id)

    print(
        "Best Development Macro F1:",
        f"{BEST_DEVELOPMENT_MACRO_F1:.6f}"
    )

    return config_id


# =========================================================
# 5. PATCH EXISTING FINAL EVALUATION PIPELINE
# =========================================================

def configure_random_search_evaluation():

    print("\nConfiguring Random Search final evaluation...")

    # Use Random Search configuration.
    base.BEST_CONFIG = BEST_CONFIG

    # Validate the selected configuration ID.
    base.EXPECTED_CONFIG_ID = EXPECTED_CONFIG_ID

    # Keep the existing feature cache.
    # Feature extraction uses configuration-specific cache keys.
    base.CACHE_DIR = Path(
        "mcts/outputs/cache"
    )

    # Redirect all output paths.
    base.OUTPUT_DIR = OUTPUT_DIR

    base.CONFIG_DIR = CONFIG_DIR

    base.PREPROCESS_DIR = PREPROCESS_DIR

    base.MODEL_DIR = MODEL_DIR

    base.EVALUATION_DIR = EVALUATION_DIR

    base.EXECUTION_DIR = EXECUTION_DIR

    # Replace the MCTS-specific configuration saver.
    base.save_configuration = (
        save_random_search_configuration
    )

    print("Random Search configuration applied.")

    print("MCTS source files remain unchanged.")


# =========================================================
# 6. MAIN
# =========================================================

def main():

    print("\n" + "=" * 65)

    print("RANDOM SEARCH FINAL MODEL EVALUATION")

    print("=" * 65)

    create_directories()

    configure_random_search_evaluation()

    print("\nStarting final evaluation...")

    print(
        "\nSelected configuration:",
        EXPECTED_CONFIG_ID
    )

    # Reuse the existing evaluation pipeline.
    # Its main() now uses the Random Search configuration
    # and Random Search output directories.

    base.main()

    print("\n" + "=" * 65)

    print("RANDOM SEARCH FINAL EVALUATION COMPLETED")

    print("=" * 65)

    print("\nResults saved in:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()