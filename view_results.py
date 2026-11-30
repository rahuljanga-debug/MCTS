from pathlib import Path
from scipy.sparse import load_npz

# Project output directory
BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "final_research_outputs" / "preprocessing"

FEATURE_FOLDERS = {
    "TEXT FEATURES": "text_features",
    "IMAGE FEATURES": "image_features",
    "FUSED FEATURES": "fused_features"
}

SPLITS = ["train", "dev", "test"]

for feature_name, folder in FEATURE_FOLDERS.items():

    print("\n" + "=" * 75)
    print(feature_name)
    print("=" * 75)

    feature_dir = RESULTS_DIR / folder

    for split in SPLITS:

        filename = f"{split}_{folder}.npz"
        filepath = feature_dir / filename

        if not filepath.exists():
            print(f"\nFile not found: {filepath}")
            continue

        matrix = load_npz(filepath)

        print("\nFile:", filename)
        print("Shape:", matrix.shape)
        print("Non-zero values:", matrix.nnz)
        print("Data type:", matrix.dtype)

        print("\nFirst 5 rows and 10 columns:")

        print(matrix[:5, :10].toarray())

print("\nFeature inspection completed.")