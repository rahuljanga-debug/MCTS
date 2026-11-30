
import os

# =========================================================
# 1. CLASSIFIER PARALLELISM
# =========================================================

# Default to 4 jobs unless the user explicitly sets another value.
os.environ.setdefault(
    "MCTS_CLASSIFIER_N_JOBS",
    "4",
)

CLASSIFIER_JOBS = int(
    os.environ["MCTS_CLASSIFIER_N_JOBS"]
)

if CLASSIFIER_JOBS < 1:
    raise ValueError(
        "MCTS_CLASSIFIER_N_JOBS must be at least 1."
    )


# IMPORTANT:
# evaluation.py must be imported only after setting the
# classifier parallelism environment variable.


import argparse
import csv
import json

from pathlib import Path

from .evaluation import (
    load_evaluation_dataset,
    evaluate_configuration,
    CACHE_DIR,
)

from .search_algorithms import (
    MonteCarloTreeSearch,
    RandomSearch,
)


# =========================================================
# 2. OUTPUT DIRECTORIES
# =========================================================

OUTPUT_DIR = Path(
    "mcts/outputs/search_results"
)

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"


# =========================================================
# 3. JSON SERIALIZATION
# =========================================================

def json_safe(value):

    """
    Convert common Python and NumPy values into JSON-safe values.
    """

    if hasattr(value, "item"):

        try:
            return value.item()
        except Exception:
            pass

    if hasattr(value, "tolist"):

        try:
            return value.tolist()
        except Exception:
            pass

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, tuple):
        return list(value)

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable."
    )


# =========================================================
# 4. ATOMIC JSON SAVE
# =========================================================

def atomic_save_json(data, path):

    """
    Write to a temporary file first.

    Replace the original only after the temporary file
    has been written successfully.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            default=json_safe,
        )

        file.flush()

        os.fsync(file.fileno())

    os.replace(
        temporary_path,
        path,
    )


# =========================================================
# 5. CHECKPOINT FUNCTIONS
# =========================================================

def get_checkpoint_path(algorithm_name):

    return CHECKPOINT_DIR / (
        f"{algorithm_name}_checkpoint.json"
    )


def save_checkpoint(
    algorithm_name,
    history,
    budget,
    seed,
):

    checkpoint = {

        "algorithm": algorithm_name,

        "evaluation_budget": budget,

        "seed": seed,

        "classifier_jobs": CLASSIFIER_JOBS,

        "completed_evaluations": len(history),

        "history": history,
    }

    path = get_checkpoint_path(
        algorithm_name
    )

    atomic_save_json(
        checkpoint,
        path,
    )

    print(
        f"\n[CHECKPOINT SAVED] "
        f"{len(history)}/{budget} evaluations"
    )


def load_checkpoint(
    algorithm_name,
    budget,
    seed,
):

    path = get_checkpoint_path(
        algorithm_name
    )

    if not path.exists():

        raise FileNotFoundError(
            f"No checkpoint found at: {path}\n"
            "Run without --resume first."
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        checkpoint = json.load(file)

    if checkpoint["algorithm"] != algorithm_name:

        raise ValueError(
            "Checkpoint algorithm does not match."
        )

    if checkpoint["seed"] != seed:

        raise ValueError(
            "Checkpoint seed does not match. "
            "Use the original seed."
        )

    history = checkpoint["history"]

    if len(history) > budget:

        raise ValueError(
            "New budget is smaller than the "
            "number of completed evaluations."
        )

    print("\n========================================")

    print("CHECKPOINT RESTORED")

    print("========================================")

    print("Algorithm:", algorithm_name)

    print("Completed evaluations:", len(history))

    print("Requested total budget:", budget)

    print("Original classifier jobs:",
          checkpoint.get("classifier_jobs", "Unknown"))

    return history


# =========================================================
# 6. SAVE FINAL RESULTS
# =========================================================

def save_results(
    algorithm_name,
    history,
    best_result,
    output_dir,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # JSON
    # -----------------------------------------------------

    json_path = output_dir / (
        f"{algorithm_name}_results.json"
    )

    result_data = {

        "algorithm": algorithm_name,

        "evaluation_budget": len(history),

        "best_result": best_result,

        "history": history,
    }

    atomic_save_json(
        result_data,
        json_path,
    )

    # -----------------------------------------------------
    # CSV
    # -----------------------------------------------------

    csv_path = output_dir / (
        f"{algorithm_name}_history.csv"
    )

    temporary_csv_path = csv_path.with_suffix(
        ".csv.tmp"
    )

    with open(
        temporary_csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "evaluation_number",
                "configuration_id",
                "macro_f1",
                "micro_f1",
                "hamming_loss",
                "runtime_seconds",
                "configuration",
            ],
        )

        writer.writeheader()

        for record in history:

            details = record.get(
                "details",
                {},
            )

            writer.writerow({

                "evaluation_number": record[
                    "evaluation_number"
                ],

                "configuration_id": record[
                    "configuration_id"
                ],

                "macro_f1": record.get(
                    "macro_f1",
                    record.get("reward"),
                ),

                "micro_f1": details.get(
                    "micro_f1",
                    None,
                ),

                "hamming_loss": details.get(
                    "hamming_loss",
                    None,
                ),

                "runtime_seconds": details.get(
                    "runtime_seconds",
                    None,
                ),

                "configuration": json.dumps(
                    record["configuration"],
                    default=json_safe,
                ),
            })

        file.flush()

        os.fsync(file.fileno())

    os.replace(
        temporary_csv_path,
        csv_path,
    )

    print("\nFinal results saved:")

    print(json_path)

    print(csv_path)


# =========================================================
# 7. PRINT BEST RESULT
# =========================================================

def print_best_result(
    algorithm_name,
    best_result,
):

    if best_result is None:

        print("No completed evaluations.")

        return

    print("\n========================================")

    print(f"{algorithm_name} BEST RESULT")

    print("========================================")

    print(
        "Best Development Macro F1:",
        f"{best_result['macro_f1']:.6f}",
    )

    print(
        "Configuration ID:",
        best_result["configuration_id"],
    )

    print("\nBest Configuration:")

    for parameter, value in (
        best_result["configuration"].items()
    ):

        print(
            f"{parameter:25}: {value}"
        )


# =========================================================
# 8. RUN ONE ALGORITHM
# =========================================================

def run_algorithm(
    algorithm_name,
    evaluator,
    budget,
    seed,
    resume,
):

    print("\n========================================")

    print("RUNNING:", algorithm_name.upper())

    print("========================================")

    # -----------------------------------------------------
    # RESTORE HISTORY IF REQUESTED
    # -----------------------------------------------------

    if resume:

        initial_history = load_checkpoint(
            algorithm_name,
            budget,
            seed,
        )

    else:

        initial_history = []

    # -----------------------------------------------------
    # CHECKPOINT CALLBACK
    # -----------------------------------------------------

    def checkpoint_callback(history):

        save_checkpoint(
            algorithm_name=algorithm_name,
            history=history,
            budget=budget,
            seed=seed,
        )

    # -----------------------------------------------------
    # MCTS
    # -----------------------------------------------------

    if algorithm_name == "mcts":

        search = MonteCarloTreeSearch(

            evaluator=evaluator,

            budget=budget,

            exploration_constant=1.414,

            random_state=seed,

            initial_history=initial_history,

            on_evaluation=checkpoint_callback,
        )

    # -----------------------------------------------------
    # RANDOM SEARCH
    # -----------------------------------------------------

    elif algorithm_name == "random_search":

        search = RandomSearch(

            evaluator=evaluator,

            budget=budget,

            random_state=seed,

            initial_history=initial_history,

            on_evaluation=checkpoint_callback,
        )

    else:

        raise ValueError(
            f"Unknown algorithm: {algorithm_name}"
        )

    # -----------------------------------------------------
    # EXECUTE SEARCH
    # -----------------------------------------------------

    history = search.search()

    best_result = search.get_best_result()

    # -----------------------------------------------------
    # SAVE FINAL RESULTS
    # -----------------------------------------------------

    save_checkpoint(
        algorithm_name,
        history,
        budget,
        seed,
    )

    save_results(
        algorithm_name,
        history,
        best_result,
        OUTPUT_DIR,
    )

    print_best_result(
        algorithm_name,
        best_result,
    )

    return history, best_result


# =========================================================
# 9. MAIN EXPERIMENT
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--budget",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--algorithm",
        choices=[
            "mcts",
            "random",
            "both",
        ],
        default="both",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the saved checkpoint.",
    )

    args = parser.parse_args()

    if args.budget < 1:

        parser.error(
            "--budget must be at least 1."
        )

    print("\n========================================")

    print("AUTOMATED DATA PREPARATION EXPERIMENT")

    print("========================================")

    print("Algorithm:", args.algorithm)

    print("Evaluation budget:", args.budget)

    print("Random seed:", args.seed)

    print("Classifier jobs:", CLASSIFIER_JOBS)

    print("Resume mode:", args.resume)

    # -----------------------------------------------------
    # LOAD ONLY TRAIN AND DEV
    # -----------------------------------------------------

    print("\nLoading training and development data...")

    df, loading_time = load_evaluation_dataset()

    print(
        f"\nDataset loading time: "
        f"{loading_time:.2f} seconds"
    )

    # -----------------------------------------------------
    # EVALUATOR
    # -----------------------------------------------------

    def evaluator(configuration):

        return evaluate_configuration(

            df=df,

            configuration=configuration,

            cache_dir=CACHE_DIR,

            return_details=True,
        )

    # -----------------------------------------------------
    # RUN MCTS
    # -----------------------------------------------------

    if args.algorithm in ["mcts", "both"]:

        mcts_history, best_mcts = run_algorithm(

            algorithm_name="mcts",

            evaluator=evaluator,

            budget=args.budget,

            seed=args.seed,

            resume=args.resume,
        )

    # -----------------------------------------------------
    # RUN RANDOM SEARCH
    # -----------------------------------------------------

    if args.algorithm in ["random", "both"]:

        random_history, best_random = run_algorithm(

            algorithm_name="random_search",

            evaluator=evaluator,

            budget=args.budget,

            seed=args.seed,

            resume=args.resume,
        )

    # -----------------------------------------------------
    # FINAL COMPARISON
    # -----------------------------------------------------

    if args.algorithm == "both":

        print("\n========================================")

        print("FINAL ALGORITHM COMPARISON")

        print("========================================")

        print(
            f"MCTS Best Macro F1       : "
            f"{best_mcts['macro_f1']:.6f}"
        )

        print(
            f"Random Search Best F1    : "
            f"{best_random['macro_f1']:.6f}"
        )

        difference = (
            best_mcts["macro_f1"]
            - best_random["macro_f1"]
        )

        print(
            f"Macro F1 Difference      : "
            f"{difference:+.6f}"
        )

        if difference > 0:

            print(
                "\nMCTS achieved a higher best "
                "development Macro F1."
            )

        elif difference < 0:

            print(
                "\nRandom Search achieved a higher "
                "best development Macro F1."
            )

        else:

            print(
                "\nBoth algorithms achieved the same "
                "best development Macro F1."
            )

    print("\n========================================")

    print("EXPERIMENT COMPLETED")

    print("========================================")


if __name__ == "__main__":

    main()
