from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from skimage.feature import hog
from scipy.sparse import load_npz

import joblib

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "final_research_outputs"
PREPROCESSING_DIR = OUTPUT_DIR / "preprocessing"

TEXT_FEATURES = (
    PREPROCESSING_DIR / "text_features" / "train_text_features.npz"
)

IMAGE_FEATURES = (
    PREPROCESSING_DIR / "image_features" / "train_image_features.npz"
)

FUSED_FEATURES = (
    PREPROCESSING_DIR / "fused_features" / "train_fused_features.npz"
)

VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"
VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading MM-IMDb dataset...")

try:
    from baseline.baseline import load_dataset

    df = load_dataset(splits=("train",))

except Exception as e:
    print("\nDataset loading failed.")
    print("Error:", e)
    sys.exit(1)

print("Training records:", len(df))


# ============================================================
# 3. LOAD SAVED FEATURE MATRICES
# ============================================================

print("\nLoading saved feature matrices...")

for path in [TEXT_FEATURES, IMAGE_FEATURES, FUSED_FEATURES]:

    if not path.exists():
        print("Missing feature file:", path)
        sys.exit(1)

X_text = load_npz(TEXT_FEATURES)
X_image = load_npz(IMAGE_FEATURES)
X_fused = load_npz(FUSED_FEATURES)

print("Text features:", X_text.shape)
print("Image features:", X_image.shape)
print("Fused features:", X_fused.shape)


# ============================================================
# 4. FIND SAVED TF-IDF VECTORIZER
# ============================================================

print("\nSearching for saved TF-IDF vectorizer...")

vectorizer = None

search_dirs = [
    OUTPUT_DIR,
    ROOT / "mcts"
]

for search_dir in search_dirs:

    if not search_dir.exists():
        continue

    for file in search_dir.rglob("*.joblib"):

        if "vectorizer" not in file.name.lower() and \
           "tfidf" not in file.name.lower():
            continue

        try:
            obj = joblib.load(file)

            if hasattr(obj, "get_feature_names_out"):

                vectorizer = obj

                print("Vectorizer found:", file)
                break

        except Exception:
            continue

    if vectorizer is not None:
        break


if vectorizer is None:

    print("\nWARNING: Saved TF-IDF vectorizer was not found.")
    print("Poster, HOG, RGB and feature visualizations can still be generated.")


# ============================================================
# 5. SELECT A MOVIE RECORD
# ============================================================

sample_index = 0

record = df.iloc[sample_index]

movie_plot = str(record["plot"])
image_path = Path(record["image_path"])

print("\nSelected movie record:")
print("Movie ID:", record["movie_id"])
print("Image:", image_path)


if not image_path.exists():

    print("\nPoster image not found:", image_path)
    sys.exit(1)


# ============================================================
# 6. ORIGINAL AND RESIZED POSTER
# ============================================================

original_image = Image.open(image_path).convert("RGB")

resized_image = original_image.resize(
    (64, 64),
    Image.Resampling.LANCZOS
)

image_array = np.asarray(resized_image)


# ============================================================
# 7. HOG FEATURE VISUALIZATION
# ============================================================

gray_image = np.asarray(
    resized_image.convert("L")
)

hog_features, hog_visualization = hog(
    gray_image,
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    visualize=True
)

print("\nHOG feature count:", len(hog_features))


# ============================================================
# 8. RGB COLOUR HISTOGRAM
# ============================================================

plt.figure(figsize=(8, 5))

for channel, color, label in [
    (0, "red", "Red"),
    (1, "green", "Green"),
    (2, "blue", "Blue")
]:

    histogram, bins = np.histogram(
        image_array[:, :, channel],
        bins=8,
        range=(0, 256)
    )

    plt.plot(
        range(8),
        histogram,
        marker="o",
        label=label
    )

plt.title("RGB Colour Histogram")
plt.xlabel("Colour Bin")
plt.ylabel("Pixel Frequency")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    VISUALIZATION_DIR / "rgb_histogram.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. DISPLAY ORIGINAL, RESIZED AND HOG IMAGES
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].imshow(original_image)
axes[0].set_title("Original Movie Poster")
axes[0].axis("off")

axes[1].imshow(resized_image)
axes[1].set_title("Resized Poster (64 x 64)")
axes[1].axis("off")

axes[2].imshow(hog_visualization, cmap="gray")
axes[2].set_title("HOG Visualization")
axes[2].axis("off")

plt.tight_layout()

plt.savefig(
    VISUALIZATION_DIR / "poster_hog_visualization.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. ORIGINAL MOVIE PLOT
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL MOVIE PLOT")
print("=" * 70)

print(movie_plot[:1500])


# ============================================================
# 11. TF-IDF TOP WORDS
# ============================================================

if vectorizer is not None:

    sample_text_features = X_text[sample_index]

    feature_names = vectorizer.get_feature_names_out()

    row = sample_text_features.toarray().flatten()

    top_indices = np.argsort(row)[-20:][::-1]

    top_words = feature_names[top_indices]

    top_scores = row[top_indices]

    plt.figure(figsize=(11, 7))

    plt.barh(
        top_words[::-1],
        top_scores[::-1]
    )

    plt.title("Top 20 TF-IDF Features for Selected Movie")
    plt.xlabel("TF-IDF Score")
    plt.ylabel("Terms")

    plt.tight_layout()

    plt.savefig(
        VISUALIZATION_DIR / "tfidf_top_words.png",
        dpi=300
    )

    plt.show()

    print("\nTop TF-IDF words:")

    for word, score in zip(top_words, top_scores):
        print(f"{word}: {score:.5f}")

else:

    print("\nSkipping TF-IDF word visualization because vectorizer is unavailable.")


# ============================================================
# 12. FUSED FEATURE VISUALIZATION
# ============================================================

fused_row = X_fused[sample_index].toarray().flatten()

text_part = fused_row[:10000]
image_part = fused_row[10000:]

fig, axes = plt.subplots(2, 1, figsize=(13, 7))

axes[0].plot(text_part)
axes[0].set_title("TF-IDF Text Features (10,000 dimensions)")
axes[0].set_xlabel("Feature Index")
axes[0].set_ylabel("Feature Weight")

axes[1].plot(image_part)
axes[1].set_title("Weighted Image Features (348 dimensions)")
axes[1].set_xlabel("Feature Index")
axes[1].set_ylabel("Feature Weight")

plt.tight_layout()

plt.savefig(
    VISUALIZATION_DIR / "fused_feature_visualization.png",
    dpi=300
)

plt.show()


# ============================================================
# 13. FEATURE SUMMARY
# ============================================================

summary = pd.DataFrame({

    "Feature Type": [
        "TF-IDF Text",
        "HOG + RGB Image",
        "Fused Multimodal"
    ],

    "Number of Features": [
        X_text.shape[1],
        X_image.shape[1],
        X_fused.shape[1]
    ],

    "Number of Training Records": [
        X_text.shape[0],
        X_image.shape[0],
        X_fused.shape[0]
    ],

    "Non-Zero Values": [
        X_text.nnz,
        X_image.nnz,
        X_fused.nnz
    ]

})

print("\nFEATURE SUMMARY")

print(summary.to_string(index=False))

summary.to_csv(
    VISUALIZATION_DIR / "feature_summary.csv",
    index=False
)


print("\n" + "=" * 70)
print("VISUALIZATION COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nAll visualizations saved in:")
print(VISUALIZATION_DIR)