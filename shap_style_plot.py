"""
SHAP-style visualisation for one Rice / ReLU-MLP test instance.

    1. Generates a TaylorPODA attribution optimised for Inclusion AUP.
    2. Independently computes native SHAP values with KernelExplainer.
    3. Evaluates both attribution vectors using the same Inclusion AUP metric.
    4. Saves SHAP-style force plots for both methods.

Run from the repository root:
    python shap_style_plot.py
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import shap

import tool_funcs


# =============================================================================
# Configuration
# =============================================================================

SEED = tool_funcs.SEED

# Match the evaluation subset in adaptation_performance_mlprelu_rice.py.
N_EVAL_SAMPLES = 100

# TaylorPODA settings: match explain_taylorpoda() in tool_funcs.py.
N_CANDIDATES = 16
DIRICHLET_SCALE = 1
APPROX = False
OBJECTIVE = "inc_aup"

# Kernel SHAP background and sampling settings.
SHAP_BACKGROUND_SIZE = 100
SHAP_NSAMPLES = "auto"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SAVE_FIGURES = True
SHOW_FIGURES = True
FIGURE_DPI = 300


# =============================================================================
# Shared experiment helpers
# =============================================================================

_REQUIRED_HELPERS = (
    "load_rice_dataset",
    "train_rice_mlp",
    "build_explanation_environment",
)

_missing_helpers = [
    name for name in _REQUIRED_HELPERS
    if not hasattr(tool_funcs, name)
]

if _missing_helpers:
    raise ImportError(
        "The current tool_funcs.py is not compatible with the Rice/ReLU-MLP "
        "experiment. Missing helper(s): "
        + ", ".join(_missing_helpers)
        + ". Please use the tool_funcs.py version that supports "
        "train_rice_mlp() and build_explanation_environment()."
    )

load_rice_dataset = tool_funcs.load_rice_dataset
train_rice_mlp = tool_funcs.train_rice_mlp
build_explanation_environment = tool_funcs.build_explanation_environment


# =============================================================================
# Utility functions
# =============================================================================

def _as_scalar(value, name):
    """Convert a scalar-like value to a Python float."""
    array = np.asarray(value).reshape(-1)
    if array.size != 1:
        raise ValueError(
            f"{name} should contain exactly one value; "
            f"received shape {np.asarray(value).shape}."
        )
    return float(array[0])


def _score_inclusion_aup(optimiser, attribution, x):
    """Evaluate one attribution vector using the shared Inclusion AUP metric."""
    attribution_column = np.asarray(
        attribution, dtype=float
    ).reshape(-1, 1)

    if attribution_column.shape[0] != x.shape[1]:
        raise ValueError(
            f"Expected {x.shape[1]} attribution values, "
            f"received {attribution_column.shape[0]}."
        )

    _, score = optimiser.present_inc_aup(attribution_column, x)
    return _as_scalar(score, "Inclusion AUP")


def _extract_single_output_shap_values(shap_values, n_features):
    """Normalise KernelExplainer output for one sample and one model output."""
    if isinstance(shap_values, list):
        if len(shap_values) != 1:
            raise ValueError(
                "Expected one SHAP output because the model callable returns "
                f"positive-class probabilities; received {len(shap_values)}."
            )
        shap_values = shap_values[0]

    values = np.asarray(shap_values, dtype=float)

    if values.ndim == 2:
        if values.shape[0] != 1:
            raise ValueError(
                f"Expected one explained sample; received SHAP shape {values.shape}."
            )
        values = values[0]
    elif values.ndim == 3:
        # Accommodate SHAP versions that retain a singleton output dimension.
        if values.shape[0] == 1 and values.shape[1] == n_features:
            values = values[0, :, 0]
        elif values.shape[0] == 1 and values.shape[2] == n_features:
            values = values[0, 0, :]
        else:
            raise ValueError(
                f"Unsupported SHAP output shape: {values.shape}."
            )
    elif values.ndim != 1:
        raise ValueError(
            f"Unsupported SHAP output shape: {values.shape}."
        )

    values = values.reshape(-1)
    if values.size != n_features:
        raise ValueError(
            f"Expected {n_features} SHAP values; received {values.size}."
        )

    return values


def _make_explanation(values, base_value, x, feature_names):
    """Create a SHAP Explanation object for plotting."""
    return shap.Explanation(
        values=np.asarray(values, dtype=float).reshape(-1),
        base_values=float(base_value),
        data=x.to_numpy(dtype=float).reshape(-1),
        feature_names=list(feature_names),
    )


def _save_force_plot(explanation, method_tag, method_title):
    """Save a SHAP-style force plot for one local explanation."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    force_path = OUTPUT_DIR / (
        f"rice_relu_mlp_first_sample_{method_tag}_force.png"
    )

    plt.close("all")
    shap.plots.force(
        explanation,
        matplotlib=True,
        show=False,
    )
    force_figure = plt.gcf()
    force_figure.suptitle(method_title, y=1.02)

    if SAVE_FIGURES:
        force_figure.savefig(
            force_path,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )

    if SHOW_FIGURES:
        plt.show()

    plt.close(force_figure)

    if SAVE_FIGURES:
        print(f"  Force plot: {force_path}")


# =============================================================================
# Main experiment
# =============================================================================

def main():
    np.random.seed(SEED)

    # 1. Load the same Rice data and train the same ReLU-MLP model as the
    #    quantitative main experiment.
    print("Loading the UCI Rice dataset...")
    X, y, class_mapping = load_rice_dataset()

    encoded_to_class = {
        encoded_label: class_name
        for class_name, encoded_label in class_mapping.items()
    }
    positive_class_name = encoded_to_class[1]
    print(f"Positive class: {positive_class_name}")

    print("\nTraining the ReLU-MLP classifier...")
    training = train_rice_mlp(
        X=X,
        y=y,
        seed=SEED,
        test_size=0.20,
    )

    model = training["model"]
    X_train = training["X_train"]
    X_test = training["X_test"]
    y_train = training["y_train"]
    y_test = training["y_test"]

    print(
        f"Training samples: {len(X_train)} | "
        f"Test samples: {len(X_test)} | "
        f"Features: {X_train.shape[1]}"
    )

    # 2. Reproduce the same 100-instance evaluation subset as the main script.
    n_eval_samples = min(N_EVAL_SAMPLES, len(X_test))
    sample_rng = np.random.default_rng(SEED)
    sample_positions = np.sort(
        sample_rng.choice(
            len(X_test),
            size=n_eval_samples,
            replace=False,
        )
    )

    # This is the first sample in the main experiment's selected evaluation
    # subset, rather than simply the first row of the complete test partition.
    test_position = int(sample_positions[0])
    x = X_test.iloc[[test_position]]
    y_true = int(y_test.iloc[test_position])
    feature_names = list(X_train.columns)

    print("\nSelected evaluation instance: 1 / {}".format(n_eval_samples))
    print(f"Position in X_test: {test_position}")
    print(f"Original row index: {x.index[0]}")
    print(f"True class: {encoded_to_class[y_true]}")

    # 3. Construct the same TaylorPODA/WeightedSHAP environment as the main
    #    experiment. The optimiser's masker is used to score both methods.
    print(
        "\nBuilding the shared explanation environment. "
        "Coalition-function estimation may take several minutes..."
    )
    explanation_context = build_explanation_environment(
        model=model,
        X_train=X_train,
        y_train=y_train,
        seed=SEED,
    )

    optimiser = explanation_context["optimiser"]
    model_callable = explanation_context["model_callable"]
    X_background = explanation_context["X_background"]

    positive_probability = _as_scalar(
        model_callable(x),
        "Positive-class probability",
    )
    predicted_label = int(positive_probability >= 0.5)

    print(f"Predicted class: {encoded_to_class[predicted_label]}")
    print(f"Positive-class probability: {positive_probability:.6f}")

    # 4. Generate TaylorPODA attribution optimised for Inclusion AUP.
    print("\nGenerating Inclusion-AUP-optimised TaylorPODA attribution...")
    tpoda_result = optimiser.generate_optimised_attribution(
        input=x,
        options=N_CANDIDATES,
        dirichlet_scale=DIRICHLET_SCALE,
        withMaskModel=1,
        approx=APPROX,
        obj=OBJECTIVE,
    )

    tpoda_values = np.asarray(
        tpoda_result["optimized attribution"],
        dtype=float,
    ).reshape(-1)

    if tpoda_values.size != x.shape[1]:
        raise ValueError(
            "TaylorPODA returned an attribution vector with an unexpected "
            f"length: expected {x.shape[1]}, received {tpoda_values.size}."
        )

    tpoda_values = np.round(tpoda_values, 8)
    tpoda_aup = _score_inclusion_aup(optimiser, tpoda_values, x)

    # Use the TaylorPODA masking model's empty-coalition output as the
    # reference value for its SHAP-style visualisation. The attribution is
    # AUP-optimised and is not assumed to satisfy SHAP local accuracy.
    tpoda_base_value = optimiser.masked_calculator.compute_masked_output(
        x,
        np.zeros(x.shape[1]),
    )
    tpoda_base_value = _as_scalar(
        tpoda_base_value,
        "TaylorPODA reference output",
    )

    tpoda_explanation = _make_explanation(
        tpoda_values,
        tpoda_base_value,
        x,
        feature_names,
    )

    # 5. Compute native, model-agnostic SHAP values for the ReLU-MLP.
    #    KernelExplainer is used because the predictor is an MLP rather than
    #    a tree ensemble. It explains the same positive-class probability.
    print("\nComputing native SHAP values with KernelExplainer...")

    background_size = min(SHAP_BACKGROUND_SIZE, len(X_background))
    background_rng = np.random.default_rng(SEED)
    background_positions = np.sort(
        background_rng.choice(
            len(X_background),
            size=background_size,
            replace=False,
        )
    )
    shap_background = X_background[background_positions]

    shap_explainer = shap.KernelExplainer(
        model_callable,
        shap_background,
        link="identity",
    )

    raw_shap_values = shap_explainer.shap_values(
        x.to_numpy(),
        nsamples=SHAP_NSAMPLES,
        l1_reg=f"num_features({x.shape[1]})",
    )
    native_shap_values = _extract_single_output_shap_values(
        raw_shap_values,
        n_features=x.shape[1],
    )

    native_shap_base_value = _as_scalar(
        shap_explainer.expected_value,
        "SHAP expected value",
    )
    native_shap_aup = _score_inclusion_aup(
        optimiser,
        native_shap_values,
        x,
    )

    native_shap_explanation = _make_explanation(
        native_shap_values,
        native_shap_base_value,
        x,
        feature_names,
    )

    shap_reconstructed_probability = (
        native_shap_base_value + float(np.sum(native_shap_values))
    )

    print(
        "Kernel SHAP reconstructed positive-class probability: "
        f"{shap_reconstructed_probability:.6f}"
    )
    print(
        "Difference from model probability: "
        f"{shap_reconstructed_probability - positive_probability:+.6g}"
    )

    # 6. Report Inclusion AUP for both attribution vectors.
    print("\n" + "=" * 68)
    print("INCLUSION AUP — first selected Rice / ReLU-MLP test instance")
    print("Lower values indicate better Inclusion AUP performance.")
    print("-" * 68)
    print(f"TaylorPODA (AUP-optimised): {tpoda_aup:.8f}")
    print(f"Native Kernel SHAP:         {native_shap_aup:.8f}")
    print(f"SHAP - TaylorPODA:          {native_shap_aup - tpoda_aup:+.8f}")
    print("=" * 68)

    # 7. Render force plots only.
    #    TaylorPODA is shown in SHAP's visual format only; its values are not
    #    native SHAP values and are not asserted to be locally additive.
    print("\nGenerating SHAP-style force plots...")

    _save_force_plot(
        tpoda_explanation,
        method_tag="taylorpoda_inc_aup",
        method_title="TaylorPODA (Inclusion-AUP optimised)",
    )

    _save_force_plot(
        native_shap_explanation,
        method_tag="native_kernel_shap",
        method_title="Native Kernel SHAP",
    )

    print("\nCompleted. No dataset, fitted model, or intermediate result was saved.")


if __name__ == "__main__":
    main()
