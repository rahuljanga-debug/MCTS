import os
import time

# Set before importing evaluation
jobs = os.getenv("MCTS_CLASSIFIER_N_JOBS", "4")

from mcts.evaluation import (
    load_evaluation_dataset,
    evaluate_configuration
)

from mcts.pipeline import get_default_configuration

print(f"\nBenchmarking with {jobs} classifier jobs")

print("Loading dataset...")
df, load_time = load_evaluation_dataset()

configuration = get_default_configuration()

print("Evaluating default configuration...")

start = time.perf_counter()

result = evaluate_configuration(
    df,
    configuration,
    return_details=True
)

elapsed = time.perf_counter() - start

print("\n========== BENCHMARK RESULTS ==========")
print("Classifier jobs:", jobs)
print("Dataset loading:", round(load_time, 2), "seconds")
print("Total evaluation:", round(elapsed, 2), "seconds")
print("Macro F1:", result["macro_f1"])
print("Micro F1:", result["micro_f1"])
print("Hamming Loss:", result["hamming_loss"])
print("Stage timings:", result["stage_timings"])
print("=======================================")