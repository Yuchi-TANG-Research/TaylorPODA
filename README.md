# TaylorPODA

**Taylor exPansion-Originated aDaptive Attribution**

TaylorPODA is a post-hoc, model-agnostic local attribution method for explaining opaque machine learning models. It introduces a flexible allocation mechanism for feature interaction effects, allowing attributions to adapt to user-defined utility objectives while preserving the underlying attribution constraints.

For methodological details and theoretical guarantees, please refer to the accompanying paper, *TaylorPODA: A Taylor Expansion-Based Method to Improve Post-Hoc Attributions for Opaque Models*.

## Experiments

The repository provides the following experimental implementations:

- **Rice (XGBoost):** Quantitative evaluation of attribution adaptability under Inclusion AUP, Exclusion AUP, Inclusion AUC and Exclusion AUC.
  ```bash
  python adaptation_performance_xgboost_rice.py
  ```

- **MNIST:** Single-instance attribution demonstration using a pre-trained classifier and low-order interaction approximation.
  ```bash
  python MNIST.py
  ```

- **SHAP-style visualisation:** Comparison of TaylorPODA and native SHAP explanations on an individual Rice classification instance.
  ```bash
  python shap_style_plot.py
  ```

Jupyter notebooks are also provided for interactive execution and visualisation.

## Areas for Future Improvement

- **Computational complexity:** Full TaylorPODA requires exhaustive computation of Harsanyi dividends across all feature subsets. This involves exponentially many coalition evaluations and constitutes the primary computational bottleneck.
- **High-dimensional inputs:** Low-order approximation can reduce computational costs but omits higher-order interactions. Its results are not equivalent to the full formulation, and the theoretical guarantees of the full method do not automatically extend to the approximation.
- **Utility objectives:** The currently implemented Inclusion/Exclusion AUP and AUC objectives serve as preliminary test cases to demonstrate the adaptability of TaylorPODA. They are not intended as universally optimal measures of attribution quality. Further application-specific utility objectives remain to be explored.

## License

See [LICENSE](LICENSE).