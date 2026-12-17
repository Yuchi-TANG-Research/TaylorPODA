"""
Single-instance MNIST explanation with TaylorPODA.

Uses the shared project-level tool_funcs.py module, loads the existing
two-class MNIST model, constructs the WeightedSHAP/TaylorPODA explanation
environment, and saves the attribution figure under output/.

Run from the project root:
    python MNIST_v6.py
"""

from pathlib import Path

import numpy as np

from tool_funcs import (
    prepare_mnist_data,
    load_mnist_model,
    build_mnist_explanation_environment,
    generate_mnist_taylorpoda_attribution,
    save_mnist_taylorpoda_figure,
)


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent

SEED = 2024
NUM_0 = 3
NUM_1 = 8

DOWNSAMPLE_LENGTH = 28
TEST_INDEX = 61

N_BACKGROUND = 1000
N_CANDIDATES = 16
RANK = 2
APPROX = True
TOP_K = DOWNSAMPLE_LENGTH * DOWNSAMPLE_LENGTH

# This selects the WeightedSHAP surrogate configuration, not the black-box
# MNIST classifier loaded below.
WEIGHTEDSHAP_SURROGATE_MODEL = "boosting"

DATA_DIR = PROJECT_ROOT / "mnist"
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / f"mnist{NUM_0}{NUM_1}_model_d{DOWNSAMPLE_LENGTH}_v3.pickle"
)
OUTPUT_DIR = PROJECT_ROOT / "output"


# =============================================================================
# Main
# =============================================================================

def run():
    np.random.seed(SEED)

    data = prepare_mnist_data(
        data_dir=DATA_DIR,
        num_0=NUM_0,
        num_1=NUM_1,
        downsample_length=DOWNSAMPLE_LENGTH,
    )

    X_train = data["X_train_flat"]
    y_train = data["y_train"]
    X_test = data["X_test_flat"]
    y_test = data["y_test"]
    X_test_images = data["X_test_images"]

    if not 0 <= TEST_INDEX < len(X_test):
        raise IndexError(
            f"TEST_INDEX={TEST_INDEX} is outside the filtered test set "
            f"(valid range: 0 to {len(X_test) - 1})."
        )

    model = load_mnist_model(MODEL_PATH)

    x = X_test[TEST_INDEX:TEST_INDEX + 1]
    original_image = X_test_images[TEST_INDEX]

    print("Building the MNIST explanation environment...")
    explanation_context = build_mnist_explanation_environment(
        model=model,
        X_train=X_train,
        y_train=y_train,
        n_background=N_BACKGROUND,
        seed=SEED,
        surrogate_model=WEIGHTEDSHAP_SURROGATE_MODEL,
    )

    model_callable = explanation_context["model_callable"]
    optimiser = explanation_context["optimiser"]

    positive_probability = float(model_callable(x)[0])
    predicted_digit = (
        NUM_1 if positive_probability >= 0.5 else NUM_0
    )
    true_digit = NUM_1 if int(y_test[TEST_INDEX]) == 1 else NUM_0

    print(f"Test index: {TEST_INDEX}")
    print(f"True digit: {true_digit}")
    print(f"Predicted digit: {predicted_digit}")
    print(f"P(digit {NUM_1}): {positive_probability:.4f}")
    print(
        f"TaylorPODA: candidates={N_CANDIDATES}, rank={RANK}, "
        f"approx={APPROX}, top_k={TOP_K}"
    )

    attribution = generate_mnist_taylorpoda_attribution(
        optimiser=optimiser,
        x=x,
        n_candidates=N_CANDIDATES,
        rank=RANK,
        approx=APPROX,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / (
        f"mnist_{NUM_0}_vs_{NUM_1}_"
        f"taylorpoda_d{DOWNSAMPLE_LENGTH}_"
        f"rank{RANK}_index{TEST_INDEX}.png"
    )

    saved_path = save_mnist_taylorpoda_figure(
        original_image=original_image,
        attribution=attribution,
        downsample_length=DOWNSAMPLE_LENGTH,
        output_path=output_path,
        top_k=TOP_K,
        attribution_title="TaylorPODA",
        dpi=300,
    )

    print(f"Figure saved to: {saved_path}")
    print("No model, dataset, or intermediate explanation object was saved.")

    return {
        "attribution": attribution,
        "output_path": saved_path,
        "true_digit": true_digit,
        "predicted_digit": predicted_digit,
        "positive_probability": positive_probability,
    }


if __name__ == "__main__":
    run()
