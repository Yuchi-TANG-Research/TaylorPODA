"""
TaylorPODA adaptation experiment:
UCI Rice (Cammeo and Osmancik) + XGBoost classifier.

The experiment evaluates four user-defined utility objectives:
    1. Inclusion AUP
    2. Exclusion AUP
    3. Inclusion AUC
    4. Exclusion AUC

For each method, the reported quantity is the improvement relative to the
Shapley-value baseline. Positive values always indicate better performance.

Run from the repository root:
    python adaptation_performance_xgboost_rice.py
"""

# %% Imports and configuration
import numpy as np
import pandas as pd

from tool_funcs import (
    SEED,
    load_rice_dataset,
    train_rice_xgboost,
    build_explanation_environment,
    explain_shap_baseline,
    explain_occ1,
    explain_lime,
    explain_weightedshap,
    explain_taylorpoda,
    calculate_shapley_improvements,
    summarise_adaptation_results,
    make_adaptation_display_table,
)

N_EVAL_SAMPLES = 100
N_BOOTSTRAP = 100
CI_LEVEL = 95


# %% Download the UCI Rice dataset
np.random.seed(SEED)

X, y, class_mapping = load_rice_dataset()

encoded_to_class = {
    encoded_label: class_name
    for class_name, encoded_label in class_mapping.items()
}
positive_class_name = encoded_to_class[1]

print(
    "Positive class for probability-based explanations: "
    f"{positive_class_name}"
)


# %% Train and evaluate the XGBoost classifier
training = train_rice_xgboost(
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


# %% Select the evaluation samples reproducibly
n_eval_samples = min(N_EVAL_SAMPLES, len(X_test))

sample_rng = np.random.default_rng(SEED)
sample_positions = np.sort(
    sample_rng.choice(
        len(X_test),
        size=n_eval_samples,
        replace=False,
    )
)

print(f"Number of test samples selected for explanation: {n_eval_samples}")


# %% Construct the shared explanation environment
print(
    "Configuring the explanation environment. "
    "The coalition-function estimation may take several minutes..."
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
feature_names = list(X_train.columns)


# %% Generate explanations and evaluate all four utility metrics
records = []

for sample_number, position in enumerate(sample_positions, start=1):
    x = X_test.iloc[[position]]
    y_true = int(y_test.iloc[position])
    original_row_index = x.index[0]

    positive_probability = float(model_callable(x)[0])

    print(
        f"[{sample_number:>3}/{n_eval_samples}] "
        f"Explaining test sample "
        f"(original row index: {original_row_index})"
    )

    record = {
        "sample_number": sample_number,
        "original_row_index": original_row_index,
        "true_label": encoded_to_class[y_true],
        "positive_class": positive_class_name,
        "positive_class_probability": positive_probability,
    }

    # Shapley baseline: one attribution vector evaluated under all four metrics.
    shap_scores = explain_shap_baseline(optimiser, x)
    for metric_name, score in shap_scores.items():
        record[f"shap_{metric_name}"] = score

    # OCC-1: one attribution vector evaluated under all four metrics.
    occ1_scores = explain_occ1(optimiser, x)
    for metric_name, score in occ1_scores.items():
        record[f"occ1_{metric_name}"] = score

    # LIME: one local attribution vector evaluated under all four metrics.
    lime_scores = explain_lime(
        optimiser=optimiser,
        model_callable=model_callable,
        X_background=X_background,
        feature_names=feature_names,
        x=x,
        seed=SEED + sample_number,
    )
    for metric_name, score in lime_scores.items():
        record[f"lime_{metric_name}"] = score

    # WeightedSHAP: objective-specific attributions.
    weightedshap_scores = explain_weightedshap(
        explanation_context=explanation_context,
        x=x,
        y_true=y_true,
    )
    for metric_name, score in weightedshap_scores.items():
        record[f"weightedshap_{metric_name}"] = score

    # TaylorPODA: optimise an attribution separately for each objective.
    taylorpoda_scores = explain_taylorpoda(optimiser, x)
    for metric_name, score in taylorpoda_scores.items():
        record[f"taylorpoda_{metric_name}"] = score

    records.append(record)


# %% Calculate paired improvements relative to the Shapley baseline
results = pd.DataFrame.from_records(records)

# Positive values always indicate improvement over Shapley.
# Values are multiplied by 100 and therefore reported in units of 10^-2.
improvements = calculate_shapley_improvements(results)


# %% Summarise and display the adaptation results
summary = summarise_adaptation_results(
    improvements=improvements,
    n_bootstrap=N_BOOTSTRAP,
    ci=CI_LEVEL,
    random_state=SEED,
)

summary_table = make_adaptation_display_table(summary)

print(
    "\nAdaptation performance relative to the Shapley baseline "
    "(mean and 95% paired-bootstrap CI; ×10^-2):"
)
print(summary_table.to_string(index=False))

print("\nDetailed numerical summary:")
print(summary.to_string(index=False))

print(
    "\nExperiment completed. No dataset, model, intermediate object, "
    "or result file was saved."
)

# Available in the current Python session / notebook kernel:
#   results       : per-sample raw metric values, including the SHAP baseline
#   improvements  : per-sample improvements relative to SHAP
#   summary       : tidy numerical summary with bootstrap confidence intervals
#   summary_table : paper-style table (Model / Data / Method / four metrics)
#   model         : fitted XGBoost classifier
