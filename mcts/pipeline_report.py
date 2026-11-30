"""
Generate preprocessing pipeline report and workflow diagram.
"""

import json

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

from mcts.pipeline import get_configuration_id


OUTPUT_DIR = Path("final_research_outputs")

CONFIG_DIR = OUTPUT_DIR / "configuration"

PREPROCESS_DIR = OUTPUT_DIR / "preprocessing"

VISUAL_DIR = OUTPUT_DIR / "visualizations"

VISUAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def generate_report():

    config_path = CONFIG_DIR / "best_configuration.json"

    with open(config_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    config = data["configuration"]

    report = {

        "research_title": (
            "Monte Carlo Tree Search-Based Automated "
            "Data Preparation, Alignment and Fusion "
            "for Multimodal Datasets"
        ),

        "configuration_id": data["configuration_id"],

        "alignment": {

            "method": "Record-level alignment",

            "description": (
                "Movie plot text and poster images are "
                "paired using their common movie identifiers."
            )

        },

        "text_processing": {

            "method": "TF-IDF",

            "lowercase": config["lowercase"],

            "stop_words": config["stop_words"],

            "ngram_range": config["ngram_range"],

            "maximum_features": config["max_text_features"],

            "minimum_document_frequency": 2,

            "fit_data": "Training split only"

        },

        "image_processing": {

            "image_resize": config["image_size"],

            "feature_extraction": [

                "Histogram of Oriented Gradients",

                "RGB Colour Histogram"

            ],

            "hog_orientations": config["hog_orientations"],

            "pixels_per_cell": config["pixels_per_cell"],

            "cells_per_block": [2, 2],

            "colour_bins_per_channel": config["colour_bins"],

            "normalization": config["image_normalization"],

            "scaler_fit_data": "Training split only"

        },

        "fusion": {

            "method": "Weighted feature-level concatenation",

            "text_weight": config["text_weight"],

            "image_weight": config["image_weight"]

        },

        "classifier": {

            "method": "One-vs-Rest LinearSVC",

            "C": 1.0,

            "maximum_iterations": 5000,

            "random_state": 42

        },

        "evaluation": {

            "mcts_selection_metric": "Development Macro F1",

            "final_evaluation_split": "Test",

            "test_used_for_configuration_selection": False

        }

    }

    output_path = (
        PREPROCESS_DIR /
        "preprocessing_pipeline_report.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            default=list
        )

    print("Pipeline report saved:", output_path)


def generate_workflow():

    fig, ax = plt.subplots(figsize=(15, 8))

    ax.set_xlim(0, 15)
    ax.set_ylim(0, 9)

    ax.axis("off")

    boxes = [

        (0.5, 6.5, 3, 1.2, "MM-IMDb Dataset\nMovie plots + posters"),

        (4.5, 6.5, 3, 1.2, "Record-level Alignment\nCommon movie IDs"),

        (9, 7.1, 2.5, 1.2, "Text Processing\nTF-IDF"),

        (9, 4.9, 2.5, 1.2, "Image Processing\nHOG + RGB Histogram"),

        (12, 6, 2.5, 1.2, "Feature Fusion\nWeighted Concatenation"),

        (8.5, 2.5, 3, 1.2, "One-vs-Rest\nLinearSVC"),

        (12, 0.5, 2.5, 1.2, "Final Test\nEvaluation")

    ]

    for x, y, width, height, label in boxes:

        box = patches.FancyBboxPatch(

            (x, y),

            width,

            height,

            boxstyle="round,pad=0.12",

            linewidth=1.5

        )

        ax.add_patch(box)

        ax.text(

            x + width / 2,

            y + height / 2,

            label,

            ha="center",

            va="center",

            fontsize=10

        )

    arrows = [

        ((3.5, 7.1), (4.5, 7.1)),

        ((7.5, 7.1), (9, 7.7)),

        ((7.5, 7.1), (9, 5.5)),

        ((11.5, 7.7), (12, 6.8)),

        ((11.5, 5.5), (12, 6.4)),

        ((13.2, 6), (10, 3.7)),

        ((11.5, 3.1), (12, 1.1))

    ]

    for start, end in arrows:

        ax.annotate(

            "",

            xy=end,

            xytext=start,

            arrowprops=dict(
                arrowstyle="->",
                linewidth=1.5
            )

        )

    ax.set_title(

        "MCTS-Based Multimodal Data Preparation and Classification",

        fontsize=15,

        pad=20

    )

    plt.tight_layout()

    output_path = (
        VISUAL_DIR /
        "preprocessing_workflow.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Workflow diagram saved:", output_path)


if __name__ == "__main__":

    generate_report()

    generate_workflow()