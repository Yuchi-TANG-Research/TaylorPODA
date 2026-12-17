"""
Utility functions used by the TaylorPODA Rice/MLP classification experiment.

This module intentionally contains only helpers used by the public example
script. It is not intended to reproduce the full historical experiment
toolbox.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from ucimlrepo import fetch_ucirepo

import TaylorPODA_engine
import weightedSHAP

import contextlib
import io
import pickle
from pathlib import Path

SEED = 2026

HIDDEN_LAYER_SIZES = (
    (64, 64, 32, 16),
    (32, 32, 32, 16),
    (64, 32, 32),
    (32, 32, 16),
)

# Metric name, objective passed to WeightedSHAP/TaylorPODA, optimiser method.
METRIC_SPECS = (
    ("inclusion_aup", "inc_aup", "present_inc_aup"),
    ("exclusion_aup", "exc_aup", "present_exc_aup"),
    ("inclusion_auc", "inc_auc", "present_inc_auc"),
    ("exclusion_auc", "exc_auc", "present_exc_auc"),
)

METRIC_LABELS = {
    "inclusion_aup": "Inclusion AUP",
    "exclusion_aup": "Exclusion AUP",
    "inclusion_auc": "Inclusion AUC",
    "exclusion_auc": "Exclusion AUC",
}

METHOD_PREFIXES = (
    ("OCC-1", "occ1"),
    ("LIME", "lime"),
    ("WeightedSHAP", "weightedshap"),
    ("TaylorPODA", "taylorpoda"),
)


# XGBoost adaptation conventions.
# The WeightedSHAP surrogate remains an MLP, as in the established
# Rice/XGBoost experiment; this does not change the black-box predictor.
WEIGHTEDSHAP_SURROGATE_MODEL = "MLP"

# Metrics for which a smaller value represents better performance.
LOWER_IS_BETTER = {
    "inclusion_aup",
    "exclusion_auc",
}


class ProbabilityModel:
    """Expose a fitted binary classifier's positive-class probability."""

    def __init__(self, model):
        self.model = model

    def __call__(self, data):
        if isinstance(data, pd.DataFrame):
            data = data.to_numpy()

        array = np.asarray(data)
        if array.ndim == 1:
            array = array.reshape(1, -1)

        return self.model.predict_proba(array)[:, 1]

    predict = __call__


def load_rice_dataset():
    """
    Download the UCI Rice (Cammeo and Osmancik) dataset.

    Returns
    -------
    X : pandas.DataFrame
        Seven numeric input features.
    y : pandas.Series
        Binary labels encoded in sorted class order.
    class_mapping : dict
        Mapping from original class names to encoded labels.
    """
    dataset = fetch_ucirepo(id=545)
    X = dataset.data.features.copy()
    target_frame = dataset.data.targets

    if target_frame is None or target_frame.shape[1] == 0:
        raise ValueError("The UCI Rice dataset did not provide a target column.")

    target_raw = target_frame.iloc[:, 0]

    if X.isna().any().any() or target_raw.isna().any():
        raise ValueError("Unexpected missing values in the UCI Rice dataset.")

    target = target_raw.astype(str).str.strip()

    X = X.apply(pd.to_numeric, errors="raise")

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(target)
    y = pd.Series(encoded, index=X.index, name="label", dtype=int)
    class_mapping = {
        str(class_name): int(label)
        for class_name, label in zip(encoder.classes_, encoder.transform(encoder.classes_))
    }

    if len(class_mapping) != 2:
        raise ValueError(
            f"Expected a binary Rice classification target; found {len(class_mapping)} classes."
        )

    print(
        f"Loaded {dataset.metadata.name}: "
        f"{len(X)} samples, {X.shape[1]} features."
    )
    print(f"Class mapping (positive class is encoded as 1): {class_mapping}")

    return X, y, class_mapping


def train_rice_mlp(X, y, seed=SEED, test_size=0.20):
    """
    Split the data and tune a ReLU MLP.

    Scaling is placed inside the cross-validation Pipeline so that each
    validation fold is scaled using its own training fold only.
    """
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
            ("mlp", MLPClassifier(random_state=seed)),
        ]
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "mlp__hidden_layer_sizes": list(HIDDEN_LAYER_SIZES),
            "mlp__activation": ["relu"],
        },
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train_raw, y_train.to_numpy())

    best_pipeline = search.best_estimator_
    scaler = best_pipeline.named_steps["scaler"]
    model = best_pipeline.named_steps["mlp"]

    X_train = pd.DataFrame(
        scaler.transform(X_train_raw),
        columns=X.columns,
        index=X_train_raw.index,
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_raw),
        columns=X.columns,
        index=X_test_raw.index,
    )

    test_probabilities = model.predict_proba(X_test.to_numpy())[:, 1]
    test_auc = float(roc_auc_score(y_test, test_probabilities))

    print(f"Best MLP parameters: {search.best_params_}")
    print(f"Best cross-validation ROC-AUC: {search.best_score_:.4f}")
    print(f"Test ROC-AUC: {test_auc:.4f}")

    return {
        "model": model,
        "scaler": scaler,
        "pipeline": best_pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "best_params": search.best_params_,
        "best_cv_auc": float(search.best_score_),
        "test_auc": test_auc,
    }


def train_rice_xgboost(X, y, seed=SEED, test_size=0.20):
    """
    Split the UCI Rice data and tune an XGBoost binary classifier.

    This is the XGBoost configuration used by the Rice adaptation experiment.
    Tree-based XGBoost does not require feature scaling, so the original
    numeric feature values are retained. Hyperparameter selection uses
    three-fold ROC-AUC cross-validation on the training partition only.

    Returns the same core keys as train_rice_mlp, allowing downstream
    explanation scripts to use either model without changing their interface.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "train_rice_xgboost requires xgboost. "
            "Install it with: pip install xgboost"
        ) from exc

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )

    search = GridSearchCV(
        estimator=base_model,
        param_grid={
            "n_estimators": [200, 400],
            "max_depth": [2, 3, 4],
            "learning_rate": [0.03, 0.10],
        },
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    # Fit with NumPy arrays. ProbabilityModel uses the same representation,
    # avoiding XGBoost feature-name mismatches at prediction time.
    search.fit(X_train.to_numpy(), y_train.to_numpy())

    model = search.best_estimator_
    test_probabilities = model.predict_proba(X_test.to_numpy())[:, 1]
    test_auc = float(roc_auc_score(y_test, test_probabilities))

    print(f"Best XGBoost parameters: {search.best_params_}")
    print(f"Best cross-validation ROC-AUC: {search.best_score_:.4f}")
    print(f"Test ROC-AUC: {test_auc:.4f}")

    return {
        "model": model,
        "X_train": X_train.copy(),
        "X_test": X_test.copy(),
        "y_train": y_train,
        "y_test": y_test,
        "best_params": search.best_params_,
        "best_cv_auc": float(search.best_score_),
        "test_auc": test_auc,
    }


def build_explanation_environment(model, X_train, y_train, seed=SEED):
    """
    Construct the shared TaylorPODA/WeightedSHAP explanation environment.

    WeightedSHAP uses a split of the training data to construct its coalition
    function. The TaylorPODA optimiser then uses the same coalition function
    as its masking model.
    """
    model_callable = ProbabilityModel(model)
    X_background = X_train.to_numpy()

    wshap_frame = X_train.copy()
    wshap_frame["label"] = y_train

    train_wshap, estimate_wshap = train_test_split(
        wshap_frame,
        test_size=0.30,
        random_state=seed,
        stratify=wshap_frame["label"],
    )

    X_train_wshap = train_wshap.iloc[:, :-1].to_numpy()
    y_train_wshap = train_wshap["label"]
    X_estimate_wshap = estimate_wshap.iloc[:, :-1].to_numpy()
    y_estimate_wshap = estimate_wshap["label"]

    problem = "classification"
    ml_model = WEIGHTEDSHAP_SURROGATE_MODEL

    # Fix NumPy's experiment-level seed before calling the coalition routine.
    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        conditional_extension = weightedSHAP.generate_coalition_function(
            model_callable,
            X_train_wshap,
            X_estimate_wshap,
            problem,
            ml_model,
        )

    optimiser = TaylorPODA_engine.Taylor_PODA_optimiser(
        model_callable,
        X_background,
        maskModel=conditional_extension,
    )

    return {
        "model_callable": model_callable,
        "X_background": X_background,
        "conditional_extension": conditional_extension,
        "optimiser": optimiser,
        "problem": problem,
        "ml_model": ml_model,
        "X_train_wshap": X_train_wshap,
        "y_train_wshap": y_train_wshap,
        "X_estimate_wshap": X_estimate_wshap,
        "y_estimate_wshap": y_estimate_wshap,
    }


def _attribution_column(values, n_features):
    """Convert an attribution vector to TaylorPODA's (features, 1) shape."""
    attribution = np.asarray(values, dtype=float).reshape(-1)

    if attribution.size != n_features:
        raise ValueError(
            f"Expected {n_features} attribution values, "
            f"but received {attribution.size}."
        )

    return attribution.reshape(n_features, 1)


def _metric_score(optimiser, attribution, x, presentation_method):
    """Evaluate one attribution vector with one optimiser metric."""
    _, score = getattr(optimiser, presentation_method)(attribution, x)
    score_array = np.asarray(score).reshape(-1)

    if score_array.size != 1:
        raise ValueError(
            f"Expected one metric value for one sample; got shape {np.asarray(score).shape}."
        )

    return float(score_array[0])


def score_attribution_all_metrics(optimiser, attribution, x):
    """Evaluate a single attribution vector using all four metrics."""
    n_features = x.shape[1]
    attribution = _attribution_column(attribution, n_features)

    return {
        metric_name: _metric_score(
            optimiser, attribution, x, presentation_method
        )
        for metric_name, _, presentation_method in METRIC_SPECS
    }


def explain_occ1(optimiser, x):
    """Generate OCC-1 attribution and evaluate all four metrics."""
    attribution = optimiser.generate_occ1_attribution(input=x)
    return score_attribution_all_metrics(optimiser, attribution, x)


def explain_lime(
    optimiser, model_callable, X_background, feature_names, x, seed=SEED
):
    """Generate LIME attribution and score it using the shared optimiser."""
    explainer = LimeTabularExplainer(
        training_data=X_background,
        mode="regression",
        feature_names=list(feature_names),
        random_state=seed,
    )

    explanation = explainer.explain_instance(
        data_row=x.to_numpy().reshape(-1),
        predict_fn=model_callable,
        num_features=len(feature_names),
    )

    local_maps = explanation.as_map()
    if not local_maps:
        raise RuntimeError("LIME returned an empty local explanation.")

    attribution = np.zeros(len(feature_names), dtype=float)
    for feature_index, weight in next(iter(local_maps.values())):
        attribution[int(feature_index)] = float(weight)

    return score_attribution_all_metrics(optimiser, attribution, x)


def explain_weightedshap(explanation_context, x, y_true):
    """
    Generate objective-specific WeightedSHAP attributions and evaluate them.

    WeightedSHAP is run separately for each objective, matching the original
    experiment design.
    """
    scores = {}
    n_features = x.shape[1]

    for metric_name, objective, presentation_method in METRIC_SPECS:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            explanation = weightedSHAP.compute_attributions(
                explanation_context["problem"],
                explanation_context["ml_model"],
                explanation_context["model_callable"],
                explanation_context["conditional_extension"],
                explanation_context["X_train_wshap"],
                explanation_context["y_train_wshap"],
                explanation_context["X_estimate_wshap"],
                explanation_context["y_estimate_wshap"],
                x.to_numpy(),
                np.asarray([y_true]),
                obj=objective,
            )

        attribution = _attribution_column(
            explanation["value_list"], n_features
        )
        scores[metric_name] = _metric_score(
            explanation_context["optimiser"],
            attribution,
            x,
            presentation_method,
        )

    return scores


def explain_taylorpoda(optimiser, x):
    """
    Generate objective-specific TaylorPODA attributions and evaluate them.

    Each objective is optimised separately, as in the original experiment.
    """
    scores = {}

    for metric_name, objective, presentation_method in METRIC_SPECS:
        explanation = optimiser.generate_optimised_attribution(
            input=x,
            options=16,
            dirichlet_scale=1,
            withMaskModel=1,
            approx=False,
            obj=objective,
        )

        attribution = _attribution_column(
            np.round(explanation["optimized attribution"], 8),
            x.shape[1],
        )
        scores[metric_name] = _metric_score(
            optimiser, attribution, x, presentation_method
        )

    return scores


def explain_shap_baseline(optimiser, x):
    """
    Obtain the Shapley-value baseline from TaylorPODA_engine.

    This preserves the established adaptation-experiment convention: the
    Shapley attribution is extracted from the optimiser and then evaluated
    under the same four presentation metrics as the other methods.
    """
    explanation = optimiser.generate_optimised_attribution(
        input=x,
        options="Shapley",
        withMaskModel=1,
    )

    attribution = _attribution_column(
        np.round(explanation["Shapley attribution"], 8),
        x.shape[1],
    )

    return score_attribution_all_metrics(optimiser, attribution, x)


def calculate_shapley_improvements(results):
    """
    Calculate per-sample improvements relative to the Shapley baseline.

    Results are expressed in units of 10^-2. Positive values always indicate
    better performance than the Shapley baseline.
    """
    required_columns = [
        f"{prefix}_{metric_name}"
        for prefix in ("shap", *(prefix for _, prefix in METHOD_PREFIXES))
        for metric_name, _, _ in METRIC_SPECS
    ]

    missing = [column for column in required_columns if column not in results]
    if missing:
        raise KeyError(f"Missing result columns: {missing}")

    improvements = pd.DataFrame(index=results.index)

    for _, prefix in METHOD_PREFIXES:
        for metric_name, _, _ in METRIC_SPECS:
            method_values = results[f"{prefix}_{metric_name}"]
            shapley_values = results[f"shap_{metric_name}"]

            if metric_name in LOWER_IS_BETTER:
                difference = shapley_values - method_values
            else:
                difference = method_values - shapley_values

            improvements[f"{prefix}_{metric_name}"] = difference * 100.0

    return improvements


def summarise_adaptation_results(
    improvements,
    n_bootstrap=100,
    ci=95,
    random_state=SEED,
):
    """Return a tidy summary of per-sample improvements over Shapley."""
    summary_stats = bootstrap_mean_ci(
        improvements,
        n_bootstrap=n_bootstrap,
        ci=ci,
        random_state=random_state,
    )

    rows = []
    for method_name, prefix in METHOD_PREFIXES:
        for metric_name, _, _ in METRIC_SPECS:
            column = f"{prefix}_{metric_name}"
            stats = summary_stats.loc[column]

            rows.append(
                {
                    "method": method_name,
                    "metric": METRIC_LABELS[metric_name],
                    "n": int(improvements[column].notna().sum()),
                    "mean": float(stats["mean"]),
                    "ci_lower": float(stats["ci_lower"]),
                    "ci_upper": float(stats["ci_upper"]),
                }
            )

    return pd.DataFrame(rows)


def _format_improvement(value):
    """Format a signed improvement with the paper's arrow convention."""
    value = float(value)

    if value > 0:
        return f"↑{value:.1f}"
    if value < 0:
        return f"↓{abs(value):.1f}"
    return "0.0"


def make_adaptation_display_table(summary):
    """
    Format adaptation results as a compact paper-style table.

    The metric columns contain mean (95% bootstrap CI), in units of 10^-2.
    """
    formatted = summary.copy()
    formatted["Mean (95% CI)"] = formatted.apply(
        lambda row: (
            f"{_format_improvement(row['mean'])} "
            f"({_format_improvement(row['ci_lower'])}, "
            f"{_format_improvement(row['ci_upper'])})"
        ),
        axis=1,
    )

    metric_order = [
        METRIC_LABELS[metric_name]
        for metric_name, _, _ in METRIC_SPECS
    ]

    table = formatted.pivot(
        index="method",
        columns="metric",
        values="Mean (95% CI)",
    ).reindex(
        index=[name for name, _ in METHOD_PREFIXES],
        columns=metric_order,
    )

    table.insert(0, "Data", "Rice")
    table.insert(0, "Model", "XGBoost")

    return table.reset_index()


def bootstrap_mean_ci(
    results_df, n_bootstrap=100, ci=95, random_state=SEED
):
    """
    Paired row-bootstrap confidence intervals for the column means.

    The same resampled row indices are applied to every metric column,
    preserving the pairing between methods and metrics for each test sample.
    """
    if not isinstance(results_df, pd.DataFrame):
        raise TypeError("results_df must be a pandas DataFrame.")
    if results_df.empty:
        raise ValueError("Cannot bootstrap an empty results DataFrame.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")
    if not 0 < ci < 100:
        raise ValueError("ci must be between 0 and 100.")

    values = results_df.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "The result matrix contains NaN or infinite values; "
            "resolve missing metric values before bootstrapping."
        )

    rng = np.random.default_rng(random_state)
    n_rows = values.shape[0]
    bootstrap_means = np.empty((n_bootstrap, values.shape[1]), dtype=float)
    chunk_size = 500

    for start in range(0, n_bootstrap, chunk_size):
        stop = min(start + chunk_size, n_bootstrap)
        sampled_indices = rng.integers(
            0, n_rows, size=(stop - start, n_rows)
        )
        bootstrap_means[start:stop] = values[sampled_indices].mean(axis=1)

    alpha = (100 - ci) / 2
    lower = np.percentile(bootstrap_means, alpha, axis=0)
    upper = np.percentile(bootstrap_means, 100 - alpha, axis=0)

    return pd.DataFrame(
        {
            "mean": values.mean(axis=0),
            "ci_lower": lower,
            "ci_upper": upper,
        },
        index=results_df.columns,
    )


def summarise_main_results(
    results, n_bootstrap=100, ci=95, random_state=SEED
):
    """Return a tidy summary for the four methods and four metrics."""
    metric_columns = [
        f"{prefix}_{metric_name}"
        for _, prefix in METHOD_PREFIXES
        for metric_name, _, _ in METRIC_SPECS
    ]

    missing_columns = [
        column for column in metric_columns if column not in results.columns
    ]
    if missing_columns:
        raise KeyError(f"Missing result columns: {missing_columns}")

    raw_summary = bootstrap_mean_ci(
        results[metric_columns],
        n_bootstrap=n_bootstrap,
        ci=ci,
        random_state=random_state,
    )

    rows = []
    for method_name, prefix in METHOD_PREFIXES:
        for metric_name, _, _ in METRIC_SPECS:
            column = f"{prefix}_{metric_name}"
            stats = raw_summary.loc[column]
            rows.append(
                {
                    "method": method_name,
                    "metric": METRIC_LABELS[metric_name],
                    "n": int(results[column].notna().sum()),
                    "mean": float(stats["mean"]),
                    "ci_lower": float(stats["ci_lower"]),
                    "ci_upper": float(stats["ci_upper"]),
                }
            )

    return pd.DataFrame(rows)


def make_summary_display_table(summary):
    """Format the tidy summary as a compact method-by-metric table."""
    formatted = summary.copy()
    formatted["Mean (95% CI)"] = formatted.apply(
        lambda row: (
            f"{row['mean']:.4f} "
            f"({row['ci_lower']:.4f}, {row['ci_upper']:.4f})"
        ),
        axis=1,
    )

    metric_order = [
        METRIC_LABELS[metric_name]
        for metric_name, _, _ in METRIC_SPECS
    ]
    return formatted.pivot(
        index="method",
        columns="metric",
        values="Mean (95% CI)",
    ).reindex(columns=metric_order)


# =============================================================================
# MNIST single-instance explanation and visualisation
# =============================================================================

def _mnist_images_to_3d(images, name="images"):
    """Return MNIST images in (n_samples, height, width) format."""
    images = np.asarray(images)

    if images.ndim == 4 and images.shape[-1] == 1:
        images = images[..., 0]

    if images.ndim == 2:
        side = int(round(np.sqrt(images.shape[1])))
        if side * side != images.shape[1]:
            raise ValueError(
                f"{name} has {images.shape[1]} columns; cannot reshape "
                "it into square images."
            )
        images = images.reshape(-1, side, side)

    if images.ndim != 3:
        raise ValueError(
            f"{name} must have shape (n, h, w) or (n, h*w); "
            f"received {images.shape}."
        )

    return images


def prepare_mnist_data(
    data_dir="datasets/mnist",
    num_0=3,
    num_1=8,
    downsample_length=28,
):
    """
    Load, filter, resize and flatten the selected two MNIST classes.

    Labels are encoded as 0 for num_0 and 1 for num_1. Pixel values are
    converted to float32 in [0, 1]. TensorFlow is imported only when resizing
    is required; the original 28x28 workflow does not require it here.
    """
    data_dir = Path(data_dir)
    paths = {
        "X_train": data_dir / "Xtrain.npy",
        "y_train": data_dir / "ytrain.npy",
        "X_test": data_dir / "Xtest.npy",
        "y_test": data_dir / "ytest.npy",
    }

    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "MNIST data files not found:\n" + "\n".join(missing)
        )

    X_train_raw = _mnist_images_to_3d(
        np.load(paths["X_train"]), "Xtrain"
    )
    y_train_raw = np.asarray(np.load(paths["y_train"])).reshape(-1)
    X_test_raw = _mnist_images_to_3d(
        np.load(paths["X_test"]), "Xtest"
    )
    y_test_raw = np.asarray(np.load(paths["y_test"])).reshape(-1)

    if len(X_train_raw) != len(y_train_raw):
        raise ValueError("Xtrain and ytrain have different sample counts.")
    if len(X_test_raw) != len(y_test_raw):
        raise ValueError("Xtest and ytest have different sample counts.")
    if X_train_raw.shape[1:] != X_test_raw.shape[1:]:
        raise ValueError("Training and test image dimensions do not match.")
    if num_0 == num_1:
        raise ValueError("num_0 and num_1 must be different digits.")
    if downsample_length < 1:
        raise ValueError("downsample_length must be a positive integer.")

    def filter_digits(images, labels):
        mask = (labels == num_0) | (labels == num_1)
        selected_images = images[mask]
        selected_labels = (labels[mask] == num_1).astype(np.int64)

        if selected_images.size == 0:
            raise ValueError(
                f"No images found for digits {num_0} and {num_1}."
            )
        if np.unique(selected_labels).size != 2:
            raise ValueError(
                f"Both digits {num_0} and {num_1} must be present."
            )

        return selected_images, selected_labels

    X_train_images, y_train = filter_digits(X_train_raw, y_train_raw)
    X_test_images, y_test = filter_digits(X_test_raw, y_test_raw)
    original_shape = tuple(X_train_images.shape[1:])

    def resize_and_scale(images):
        if images.shape[1:] == (downsample_length, downsample_length):
            resized = images.astype(np.float32, copy=False)
        else:
            import tensorflow as tf

            image_tensor = tf.convert_to_tensor(
                images[..., np.newaxis],
                dtype=tf.float32,
            )
            resized = tf.image.resize(
                image_tensor,
                size=(downsample_length, downsample_length),
                method="area",
            ).numpy()[..., 0]

        # The source MNIST arrays are normally 8-bit [0, 255]. This also
        # supports arrays that have already been normalised to [0, 1].
        if resized.size and float(np.nanmax(resized)) > 1.0:
            resized = resized / 255.0

        return resized.astype(np.float32, copy=False)

    X_train_scaled = resize_and_scale(X_train_images)
    X_test_scaled = resize_and_scale(X_test_images)

    X_train_flat = X_train_scaled.reshape(len(X_train_scaled), -1)
    X_test_flat = X_test_scaled.reshape(len(X_test_scaled), -1)

    print(
        f"MNIST {num_0}-vs-{num_1}: "
        f"{len(X_train_flat)} training and {len(X_test_flat)} test images."
    )
    print(
        f"Image size: {original_shape[0]}x{original_shape[1]} -> "
        f"{downsample_length}x{downsample_length}; "
        f"{X_train_flat.shape[1]} input features."
    )

    return {
        "X_train_images": X_train_images,
        "y_train": y_train,
        "X_test_images": X_test_images,
        "y_test": y_test,
        "X_train_flat": X_train_flat,
        "X_test_flat": X_test_flat,
        "original_shape": original_shape,
    }


def load_mnist_model(model_path):
    """Load the existing pre-trained MNIST classifier; do not retrain it."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Pre-trained MNIST model not found: {model_path.resolve()}"
        )

    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The loaded MNIST classifier must implement predict_proba()."
        )

    return model


def build_mnist_explanation_environment(
    model,
    X_train,
    y_train,
    n_background=1000,
    seed=2024,
    surrogate_model="boosting",
):
    """
    Build the WeightedSHAP coalition function and TaylorPODA optimiser.

    Background selection and the 70/30 WeightedSHAP split follow MNIST.py.
    The 'boosting' argument configures WeightedSHAP's surrogate model; it
    does not replace the pre-trained MNIST black-box classifier.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train).reshape(-1)

    if X_train.ndim != 2:
        raise ValueError("X_train must be a two-dimensional feature matrix.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train have different sample counts.")
    if len(X_train) < 2:
        raise ValueError("At least two training samples are required.")

    n_background = min(int(n_background), len(X_train))
    if n_background < 2:
        raise ValueError("n_background must be at least 2.")

    # Match the legacy np.random.seed(seed) + np.random.choice behaviour,
    # while keeping sample selection independent of the global RNG state.
    rng = np.random.RandomState(seed)
    selected = rng.choice(
        len(X_train),
        size=n_background,
        replace=False,
    )
    X_background = X_train[selected]
    y_background = y_train[selected]

    background_with_labels = np.column_stack(
        (X_background, y_background)
    )
    train_wshap, estimate_wshap = train_test_split(
        background_with_labels,
        test_size=0.30,
        random_state=seed,
    )

    X_train_wshap = train_wshap[:, :-1]
    y_train_wshap = train_wshap[:, -1]
    X_estimate_wshap = estimate_wshap[:, :-1]
    y_estimate_wshap = estimate_wshap[:, -1]

    model_callable = ProbabilityModel(model)
    problem = "classification"

    # Coalition generation uses stochastic subset sampling. Fixing the
    # experiment-level seed improves repeatability, although exact numerical
    # identity may still depend on the third-party implementation/version.
    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        conditional_extension = weightedSHAP.generate_coalition_function(
            model_callable,
            X_train_wshap,
            X_estimate_wshap,
            problem,
            surrogate_model,
        )

    optimiser = TaylorPODA_engine.Taylor_PODA_optimiser(
        model_callable,
        X_background,
        maskModel=conditional_extension,
    )

    return {
        "model_callable": model_callable,
        "X_background": X_background,
        "y_background": y_background,
        "conditional_extension": conditional_extension,
        "optimiser": optimiser,
        "problem": problem,
        "surrogate_model": surrogate_model,
        "X_train_wshap": X_train_wshap,
        "y_train_wshap": y_train_wshap,
        "X_estimate_wshap": X_estimate_wshap,
        "y_estimate_wshap": y_estimate_wshap,
    }


def generate_mnist_taylorpoda_attribution(
    optimiser,
    x,
    n_candidates=16,
    rank=2,
    approx=True,
):
    """Generate the rank-constrained TaylorPODA attribution for one image."""
    explanation = optimiser.generate_optimised_attribution(
        input=x,
        options=n_candidates,
        withMaskModel=1,
        rank=rank,
        approx=approx,
    )

    attribution = np.asarray(
        explanation["optimized attribution"],
        dtype=float,
    ).reshape(-1)

    if attribution.size != x.shape[1]:
        raise ValueError(
            f"Expected {x.shape[1]} attribution values; "
            f"received {attribution.size}."
        )

    return np.round(attribution, 6)


def retain_top_k_by_abs(array, k):
    """Retain the k entries with the largest absolute values."""
    array = np.asarray(array)
    flat = array.reshape(-1)

    if k <= 0:
        return np.zeros_like(array)
    if k >= flat.size:
        return array.copy()

    indices = np.argpartition(np.abs(flat), -k)[-k:]
    retained = np.zeros_like(flat)
    retained[indices] = flat[indices]
    return retained.reshape(array.shape)


def save_mnist_taylorpoda_figure(
    original_image,
    attribution,
    downsample_length,
    output_path,
    top_k=None,
    attribution_title="TaylorPODA",
    dpi=300,
):
    """Save an original-image / TaylorPODA-overlay figure as a PNG."""
    import matplotlib.pyplot as plt

    original_image = np.asarray(original_image)
    if original_image.ndim != 2:
        raise ValueError(
            f"original_image must be two-dimensional; got {original_image.shape}."
        )

    attribution = np.asarray(attribution, dtype=float).reshape(-1)
    expected_size = downsample_length * downsample_length
    if attribution.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} attribution values; "
            f"received {attribution.size}."
        )

    attribution_map = attribution.reshape(
        downsample_length,
        downsample_length,
    )
    if top_k is not None:
        attribution_map = retain_top_k_by_abs(
            attribution_map,
            int(top_k),
        )

    if attribution_map.shape == original_image.shape:
        overlay_values = attribution_map
    elif (
        original_image.shape[0] % downsample_length == 0
        and original_image.shape[1] % downsample_length == 0
    ):
        scale_h = original_image.shape[0] // downsample_length
        scale_w = original_image.shape[1] // downsample_length
        overlay_values = np.repeat(
            np.repeat(attribution_map, scale_h, axis=0),
            scale_w,
            axis=1,
        )
    else:
        import tensorflow as tf

        overlay_values = tf.image.resize(
            attribution_map[..., np.newaxis],
            size=original_image.shape,
            method="bilinear",
        ).numpy()[..., 0]

    colour_limit = float(np.max(np.abs(overlay_values)))
    if not np.isfinite(colour_limit) or colour_limit == 0:
        colour_limit = 1e-12

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.5))

    axes[0].imshow(original_image, cmap="gray")
    axes[0].set_title("Original image", fontsize=15)
    axes[0].axis("off")

    axes[1].imshow(original_image, cmap="gray", alpha=0.5)
    axes[1].imshow(
        overlay_values,
        cmap="coolwarm",
        alpha=0.9,
        vmin=-colour_limit,
        vmax=colour_limit,
    )
    axes[1].set_title(attribution_title, fontsize=15)
    axes[1].axis("off")

    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.96,
        bottom=0.02,
        wspace=0.04,
    )
    fig.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)

    return output_path
