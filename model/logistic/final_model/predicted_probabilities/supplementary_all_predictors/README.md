# Reproduce the supplementary predicted probability analysis

From the workspace root, use the existing Python 3.12.14 virtual environment:

```sh
.venv/bin/python -B model/logistic/final_model/predicted_probabilities/supplementary_all_predictors/reproduce_supplementary_analysis.py --output-dir /tmp/logistic_supplementary_reproduction
```

Choose a new output directory: the script refuses an existing directory, including
this directory. Relative output paths are resolved from the current working directory;
input paths are resolved from the script's location within the repository.

Inputs are the existing root-level `logistic_customer_features.csv`, original-model
`estimation/coefficients.csv`, and `marginal_effects/verified_coefficient_covariance.csv`.
No model is fitted and no source file is changed. The script requires the existing
NumPy, pandas and SciPy dependencies; no additional installation is needed.

The output is six CSVs (selected values, reference profile, distributions,
probabilities, contrasts and empirical support) plus `supplementary_analysis.md`.
Calculations use full precision; CSVs use 17 significant digits and are checked for
numerical round-trip preservation. The report is the preserved narrative for this
fixed dataset and specification, not an automatically updated report for other data.

Verification against the current saved outputs found exact numerical equality for
all six CSVs and byte-for-byte equality of the report. See the report for the
transformations, delta method, neighborhood definitions and interpretation limitations.
The presentation script in `model/logistic/presentation_visualizations/` reads the
approved saved supplementary CSV, rather than overwriting or substituting it with a
reproduction. Reproduction outputs should remain outside the repository.
