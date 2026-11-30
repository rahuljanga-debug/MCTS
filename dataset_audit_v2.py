import os
import json
import csv
import argparse
from collections import Counter, defaultdict

try:
    from PIL import Image
except ImportError:
    raise SystemExit(
        "Pillow is required. Install it using: pip install pillow"
    )


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_splits(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    required = ["train", "dev", "test"]

    if not isinstance(data, dict):
        raise ValueError("split.json must contain a JSON object.")

    for name in required:
        if name not in data or not isinstance(data[name], list):
            raise ValueError(
                f"Expected split.json to contain a list named '{name}'."
            )

    return {
        name: [str(x).strip() for x in data[name]]
        for name in required
    }


def index_files(folder):
    """
    Index files by filename stem.
    Preserve duplicate stems rather than silently overwriting them.
    """
    result = defaultdict(list)

    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        if not os.path.isfile(path):
            continue

        stem, ext = os.path.splitext(filename)

        if ext.lower() == ".json":
            result[stem].append(path)

        elif ext.lower() in [".jpg", ".jpeg"]:
            result[stem].append(path)

    return result


def check_image(path):
    try:
        with Image.open(path) as img:
            img.verify()

        # Reopen and force pixel decoding.
        with Image.open(path) as img:
            img.load()

        return True, ""

    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    dataset_dir = os.path.join(root, "dataset")
    split_path = os.path.join(root, "split.json")

    output_dir = os.path.join(root, "audit_reports_v2")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isdir(dataset_dir):
        raise SystemExit(f"Dataset folder not found: {dataset_dir}")

    if not os.path.isfile(split_path):
        raise SystemExit(f"split.json not found: {split_path}")

    print("Loading splits...")
    splits = load_splits(split_path)

    print("Indexing files...")
    file_index = index_files(dataset_dir)

    json_files = {
        k: v for k, v in file_index.items()
        if any(p.lower().endswith(".json") for p in v)
    }

    image_files = {
        k: v for k, v in file_index.items()
        if any(p.lower().endswith((".jpg", ".jpeg")) for p in v)
    }

    # Detect duplicate filename stems.
    duplicate_json = {
        k: v for k, v in json_files.items()
        if sum(p.lower().endswith(".json") for p in v) > 1
    }

    duplicate_images = {
        k: v for k, v in image_files.items()
        if sum(p.lower().endswith((".jpg", ".jpeg")) for p in v) > 1
    }

    # Validate JSON records.
    valid_records = {}
    invalid_json_rows = []
    missing_plot_rows = []
    missing_genre_rows = []

    print("Validating JSON records...")

    for movie_id, paths in json_files.items():
        json_paths = [
            p for p in paths if p.lower().endswith(".json")
        ]

        if len(json_paths) != 1:
            continue

        path = json_paths[0]

        try:
            with open(path, "r", encoding="utf-8") as f:
                record = json.load(f)

            if not isinstance(record, dict):
                raise ValueError("JSON root is not an object")

            plot = record.get("plot")
            genres = record.get("genres")

            # Normalize plot.
            if isinstance(plot, list):
                plot_text = " ".join(
                    str(x).strip() for x in plot
                    if x is not None and str(x).strip()
                )
            elif isinstance(plot, str):
                plot_text = plot.strip()
            else:
                plot_text = ""

            # Normalize genres.
            if isinstance(genres, list):
                genre_list = sorted({
                    str(x).strip()
                    for x in genres
                    if x is not None and str(x).strip()
                })
            else:
                genre_list = []

            if not plot_text:
                missing_plot_rows.append({"movie_id": movie_id})

            if not genre_list:
                missing_genre_rows.append({"movie_id": movie_id})

            valid_records[movie_id] = {
                "plot": plot_text,
                "genres": genre_list
            }

        except Exception as e:
            invalid_json_rows.append({
                "movie_id": movie_id,
                "error": str(e)
            })

    # Validate image files.
    readable_images = set()
    corrupt_image_rows = []

    print("Checking image readability...")

    for movie_id, paths in image_files.items():
        image_paths = [
            p for p in paths
            if p.lower().endswith((".jpg", ".jpeg"))
        ]

        # Ambiguous duplicate image IDs are not accepted.
        if len(image_paths) != 1:
            continue

        path = image_paths[0]
        readable, error = check_image(path)

        if readable:
            readable_images.add(movie_id)
        else:
            corrupt_image_rows.append({
                "movie_id": movie_id,
                "file": os.path.basename(path),
                "error": error
            })

    # Check split duplicates and overlaps.
    split_sets = {
        name: set(ids) for name, ids in splits.items()
    }

    duplicate_split_rows = []

    for name, ids in splits.items():
        counts = Counter(ids)

        for movie_id, count in counts.items():
            if count > 1:
                duplicate_split_rows.append({
                    "split": name,
                    "movie_id": movie_id,
                    "count": count
                })

    overlap_rows = []

    names = ["train", "dev", "test"]

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]

            for movie_id in sorted(
                split_sets[a] & split_sets[b]
            ):
                overlap_rows.append({
                    "split_1": a,
                    "split_2": b,
                    "movie_id": movie_id
                })

    # Build usable records separately for each split.
    split_summary = {}
    genre_rows = []
    record_rows = []

    usable_by_split = {}

    for split_name, ids in splits.items():
        split_ids = set(ids)

        json_matches = split_ids & set(valid_records)
        image_matches = split_ids & set(image_files)
        readable_matches = split_ids & readable_images

        usable = (
            split_ids
            & set(valid_records)
            & readable_images
        )

        # Require non-empty plot and genre labels.
        usable = {
            movie_id for movie_id in usable
            if valid_records[movie_id]["plot"]
            and valid_records[movie_id]["genres"]
        }

        usable_by_split[split_name] = usable

        genre_counts = Counter()

        for movie_id in sorted(usable):
            genres = valid_records[movie_id]["genres"]

            genre_counts.update(genres)

            record_rows.append({
                "split": split_name,
                "movie_id": movie_id,
                "genres": "|".join(genres),
                "plot_length": len(
                    valid_records[movie_id]["plot"]
                )
            })

        split_summary[split_name] = {
            "split_ids": len(ids),
            "unique_split_ids": len(split_ids),
            "json_matches": len(json_matches),
            "image_matches": len(image_matches),
            "readable_images": len(readable_matches),
            "usable_paired_records": len(usable),
            "excluded_from_usable": len(split_ids - usable),
            "unique_genres": len(genre_counts)
        }

        for genre, count in genre_counts.most_common():
            genre_rows.append({
                "split": split_name,
                "genre": genre,
                "record_count": count
            })

    # Check whether any genre is missing from training.
    train_genres = {
        row["genre"] for row in genre_rows
        if row["split"] == "train"
    }

    all_genres = {
        row["genre"] for row in genre_rows
    }

    missing_training_genres = sorted(all_genres - train_genres)

    # Rare labels in usable training data.
    train_genre_counts = Counter()

    for movie_id in usable_by_split["train"]:
        train_genre_counts.update(
            valid_records[movie_id]["genres"]
        )

    rare_training_genres = [
        {
            "genre": genre,
            "training_records": count
        }
        for genre, count in sorted(
            train_genre_counts.items(),
            key=lambda x: x[1]
        )
        if count < 20
    ]

    # Summary.
    summary = {
        "local_json_files": len(json_files),
        "local_image_files": len(image_files),
        "valid_json_records": len(valid_records),
        "invalid_json_records": len(invalid_json_rows),
        "missing_plot": len(missing_plot_rows),
        "missing_genres": len(missing_genre_rows),
        "readable_images": len(readable_images),
        "corrupt_images": len(corrupt_image_rows),
        "duplicate_json_stems": len(duplicate_json),
        "duplicate_image_stems": len(duplicate_images),
        "duplicate_split_ids": len(duplicate_split_rows),
        "split_overlap_count": len(overlap_rows),
        "missing_training_genres": missing_training_genres,
        "rare_training_genres": rare_training_genres,
        "splits": split_summary
    }

    # Save reports.
    with open(
        os.path.join(output_dir, "audit_summary_v2.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    write_csv(
        os.path.join(output_dir, "usable_records.csv"),
        record_rows,
        ["split", "movie_id", "genres", "plot_length"]
    )

    write_csv(
        os.path.join(output_dir, "genre_distribution_by_split.csv"),
        genre_rows,
        ["split", "genre", "record_count"]
    )

    write_csv(
        os.path.join(output_dir, "invalid_json.csv"),
        invalid_json_rows,
        ["movie_id", "error"]
    )

    write_csv(
        os.path.join(output_dir, "corrupt_images.csv"),
        corrupt_image_rows,
        ["movie_id", "file", "error"]
    )

    write_csv(
        os.path.join(output_dir, "missing_plot.csv"),
        missing_plot_rows,
        ["movie_id"]
    )

    write_csv(
        os.path.join(output_dir, "missing_genres.csv"),
        missing_genre_rows,
        ["movie_id"]
    )

    write_csv(
        os.path.join(output_dir, "duplicate_split_ids.csv"),
        duplicate_split_rows,
        ["split", "movie_id", "count"]
    )

    write_csv(
        os.path.join(output_dir, "split_overlaps.csv"),
        overlap_rows,
        ["split_1", "split_2", "movie_id"]
    )

    write_csv(
        os.path.join(output_dir, "rare_training_genres.csv"),
        rare_training_genres,
        ["genre", "training_records"]
    )

    print("\n========== AUDIT SUMMARY ==========")
    print(json.dumps(summary, indent=4))
    print("\nReports saved in:", output_dir)


if __name__ == "__main__":
    main()