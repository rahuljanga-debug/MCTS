
import os
import json
import csv
import argparse
from collections import Counter

# -------------------------------------------------
# 1. CONFIGURATION
# -------------------------------------------------

parser = argparse.ArgumentParser(
    description="Audit IMM-IMDb text-image dataset"
)

parser.add_argument(
    "--root",
    required=True,
    help="Path to folder containing dataset/ and split.json"
)

args = parser.parse_args()

ROOT = args.root
DATASET_DIR = os.path.join(ROOT, "dataset")
SPLIT_FILE = os.path.join(ROOT, "split.json")

OUTPUT_DIR = os.path.join(ROOT, "audit_reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------
# 2. CHECK DATASET PATHS
# -------------------------------------------------

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )

if not os.path.isfile(SPLIT_FILE):
    raise FileNotFoundError(
        f"split.json not found: {SPLIT_FILE}"
    )

print("\n========== IMM-IMDb DATASET AUDIT ==========\n")

# -------------------------------------------------
# 3. LOAD SPLIT.JSON
# -------------------------------------------------

with open(SPLIT_FILE, "r", encoding="utf-8") as f:
    splits = json.load(f)

required_splits = ["train", "dev", "test"]

for split in required_splits:
    if split not in splits:
        raise ValueError(f"Missing split: {split}")

# Preserve IDs as strings, including leading zeros.
split_ids = {
    name: [str(x).strip() for x in splits[name]]
    for name in required_splits
}

# -------------------------------------------------
# 4. SCAN LOCAL FILES
# -------------------------------------------------

json_files = {}
image_files = {}

for filename in os.listdir(DATASET_DIR):

    path = os.path.join(DATASET_DIR, filename)
    stem, ext = os.path.splitext(filename)

    ext = ext.lower()

    if ext == ".json":
        json_files[stem] = path

    elif ext in [".jpg", ".jpeg"]:
        image_files[stem] = path

json_ids = set(json_files.keys())
image_ids = set(image_files.keys())

print("LOCAL FILE COUNTS")
print("----------------------------------")
print("JSON files:", len(json_ids))
print("JPEG/JPG images:", len(image_ids))
print("Total files:", len(json_ids) + len(image_ids))

# -------------------------------------------------
# 5. CHECK SPLIT DISTRIBUTION
# -------------------------------------------------

print("\nSPLIT DISTRIBUTION")
print("----------------------------------")

for name in required_splits:
    print(f"{name.upper():10}: {len(split_ids[name])}")

# -------------------------------------------------
# 6. CHECK SPLIT OVERLAP
# -------------------------------------------------

print("\nSPLIT OVERLAP")
print("----------------------------------")

train_set = set(split_ids["train"])
dev_set = set(split_ids["dev"])
test_set = set(split_ids["test"])

print("Train ∩ Dev:", len(train_set & dev_set))
print("Train ∩ Test:", len(train_set & test_set))
print("Dev ∩ Test:", len(dev_set & test_set))

# Duplicate IDs within individual splits
for name in required_splits:
    values = split_ids[name]
    duplicates = len(values) - len(set(values))
    print(f"Duplicate IDs in {name}: {duplicates}")

# -------------------------------------------------
# 7. MATCH SPLIT IDs WITH LOCAL FILES
# -------------------------------------------------

print("\nSPLIT ID MATCHING")
print("----------------------------------")

split_matching = {}

for name in required_splits:

    ids = set(split_ids[name])

    matched_json = ids & json_ids
    matched_images = ids & image_ids

    paired = matched_json & matched_images

    split_matching[name] = {
        "split_count": len(split_ids[name]),
        "json_matches": len(matched_json),
        "image_matches": len(matched_images),
        "paired_matches": len(paired),
        "missing_json": ids - json_ids,
        "missing_images": ids - image_ids,
        "paired_ids": paired
    }

    print(f"\n{name.upper()}")
    print("Split IDs:", len(ids))
    print("Matching JSON:", len(matched_json))
    print("Matching images:", len(matched_images))
    print("Complete pairs:", len(paired))
    print("Missing JSON:", len(ids - json_ids))
    print("Missing images:", len(ids - image_ids))

# -------------------------------------------------
# 8. VALIDATE JSON RECORDS
# -------------------------------------------------

print("\nJSON VALIDATION")
print("----------------------------------")

valid_json = {}
invalid_json = []

for movie_id, path in json_files.items():

    try:
        with open(path, "r", encoding="utf-8") as f:
            record = json.load(f)

        if not isinstance(record, dict):
            raise ValueError("JSON root is not an object")

        valid_json[movie_id] = record

    except Exception as e:
        invalid_json.append({
            "movie_id": movie_id,
            "error": str(e)
        })

print("Valid JSON files:", len(valid_json))
print("Invalid JSON files:", len(invalid_json))

# -------------------------------------------------
# 9. AUDIT PLOTS AND GENRES
# -------------------------------------------------

print("\nTEXT AND LABEL AUDIT")
print("----------------------------------")

missing_plot = []
missing_genres = []
valid_records = []

genre_counter = Counter()
label_count_counter = Counter()

genre_records = []

for movie_id, record in valid_json.items():

    # Plot
    plots = record.get("plot")

    if isinstance(plots, str):
        plots = [plots]

    if not isinstance(plots, list):
        plots = []

    plots = [
        str(p).strip()
        for p in plots
        if p is not None and str(p).strip()
    ]

    if not plots:
        missing_plot.append(movie_id)

    # Genres
    genres = record.get("genres")

    if isinstance(genres, str):
        genres = [genres]

    if not isinstance(genres, list):
        genres = []

    genres = sorted({
        str(g).strip()
        for g in genres
        if g is not None and str(g).strip()
    })

    if not genres:
        missing_genres.append(movie_id)

    for genre in genres:
        genre_counter[genre] += 1

    label_count_counter[len(genres)] += 1

    if plots and genres:
        valid_records.append(movie_id)

    genre_records.append({
        "movie_id": movie_id,
        "genres": "|".join(genres),
        "genre_count": len(genres),
        "has_plot": bool(plots),
        "has_genres": bool(genres)
    })

print("Records missing plot:", len(missing_plot))
print("Records missing genres:", len(missing_genres))
print("Records with both plot and genres:", len(valid_records))

# -------------------------------------------------
# 10. GENRE DISTRIBUTION
# -------------------------------------------------

print("\nGENRE DISTRIBUTION")
print("----------------------------------")

for genre, count in genre_counter.most_common():
    print(f"{genre:25} {count}")

print("\nMULTI-LABEL DISTRIBUTION")
print("----------------------------------")

for labels, count in sorted(label_count_counter.items()):
    print(f"{labels} genre(s): {count} movies")

# -------------------------------------------------
# 11. CHECK IMAGE-JOSN MATCHING
# -------------------------------------------------

json_without_image = json_ids - image_ids
image_without_json = image_ids - json_ids

print("\nUNMATCHED LOCAL FILES")
print("----------------------------------")
print("JSON without image:", len(json_without_image))
print("Image without JSON:", len(image_without_json))

# -------------------------------------------------
# 12. CREATE CSV REPORTS
# -------------------------------------------------

def write_csv(filename, rows, fieldnames):

    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Created:", path)


# Genre distribution
genre_rows = [
    {
        "genre": genre,
        "count": count
    }
    for genre, count in genre_counter.most_common()
]

write_csv(
    "genre_distribution.csv",
    genre_rows,
    ["genre", "count"]
)

# Record-level genre report
write_csv(
    "record_genre_report.csv",
    genre_records,
    [
        "movie_id",
        "genres",
        "genre_count",
        "has_plot",
        "has_genres"
    ]
)

# Invalid JSON report
write_csv(
    "invalid_json_report.csv",
    invalid_json,
    ["movie_id", "error"]
)

# Missing plot report
write_csv(
    "missing_plot.csv",
    [{"movie_id": x} for x in missing_plot],
    ["movie_id"]
)

# Missing genre report
write_csv(
    "missing_genres.csv",
    [{"movie_id": x} for x in missing_genres],
    ["movie_id"]
)

# Unmatched file reports
write_csv(
    "json_without_image.csv",
    [{"movie_id": x} for x in sorted(json_without_image)],
    ["movie_id"]
)

write_csv(
    "image_without_json.csv",
    [{"movie_id": x} for x in sorted(image_without_json)],
    ["movie_id"]
)

# Split matching report
split_rows = []

for name, info in split_matching.items():

    split_rows.append({
        "split": name,
        "split_count": info["split_count"],
        "json_matches": info["json_matches"],
        "image_matches": info["image_matches"],
        "paired_matches": info["paired_matches"],
        "missing_json": len(info["missing_json"]),
        "missing_images": len(info["missing_images"])
    })

write_csv(
    "split_matching_report.csv",
    split_rows,
    [
        "split",
        "split_count",
        "json_matches",
        "image_matches",
        "paired_matches",
        "missing_json",
        "missing_images"
    ]
)

# -------------------------------------------------
# 13. SAVE SUMMARY JSON
# -------------------------------------------------

summary = {
    "local_json_files": len(json_ids),
    "local_images": len(image_ids),
    "valid_json": len(valid_json),
    "invalid_json": len(invalid_json),
    "missing_plot": len(missing_plot),
    "missing_genres": len(missing_genres),
    "records_with_plot_and_genres": len(valid_records),
    "unique_genres": len(genre_counter),
    "genre_distribution": dict(genre_counter),
    "multi_label_distribution": dict(label_count_counter),
    "json_without_image": len(json_without_image),
    "image_without_json": len(image_without_json),
    "splits": {
        name: {
            "split_count": info["split_count"],
            "json_matches": info["json_matches"],
            "image_matches": info["image_matches"],
            "paired_matches": info["paired_matches"]
        }
        for name, info in split_matching.items()
    }
}

summary_path = os.path.join(
    OUTPUT_DIR,
    "audit_summary.json"
)

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n========== AUDIT COMPLETED ==========")
print("Reports saved in:", OUTPUT_DIR)
print("Summary:", summary_path)
