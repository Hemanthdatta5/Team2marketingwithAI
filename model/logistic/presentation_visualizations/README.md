# Reproduce the presentation visualizations

From the workspace root, using the existing Python 3.12.14 environment:

```sh
.venv/bin/python -B model/logistic/presentation_visualizations/reproduce_presentation_visualizations.py --output-dir /tmp/logistic_presentation_reproduction
```

Choose a new output directory. The script refuses any existing output directory,
so the approved graphics here cannot be overwritten. Inputs are resolved relative
to the script's repository location. Relative output paths are resolved from the
current working directory. Matplotlib caches default to the operating system's
temporary directory; no project cache or dependency changes are required.

The script uses the existing NumPy, pandas and Matplotlib dependencies. It reads:

- `logistic_customer_outcomes.csv` for the 2,807-customer outcome distribution.
- Saved original and interaction `predicted_probabilities.csv` and `fixed_controls.csv`.
- Original-model `average_discrete_changes.csv`, restricted to full-sample contrasts.
- Saved supplementary `predicted_probabilities.csv` for the five-panel figure.
- Fixed study dates from the agreed design for the timeline.

No model is fitted, and no probabilities, confidence intervals or marginal effects
are re-estimated by this script. It exports these six PNG/SVG pairs:

| Filename stem | Inches | PNG pixels at 300 DPI |
|---|---|---|
| analytical_timeline | 12 × 3 | 3600 × 900 |
| repeat_purchase_distribution | 6 × 3 | 1800 × 900 |
| original_predicted_probabilities | 6 × 4 | 1800 × 1200 |
| original_average_discrete_changes | 6 × 4 | 1800 × 1200 |
| interaction_predicted_probabilities | 6 × 4 | 1800 × 1200 |
| original_supplementary_all_predictors | 12 × 5.5 | 3600 × 1650 |

All figures have transparent backgrounds and retain the yellow/black/gray palette.
Reference AOV labels are rounded for display; source probabilities already use the
exact saved controls. Error bars use the saved confidence interval endpoints.

## Verification and scope

The supplementary five-panel and interaction probability PNGs reproduce
pixel-for-pixel in the current environment. The earlier timeline, donut, original
probability and discrete-change plotting code was reconstructed from the saved
results and approved graphics because its original temporary source was unavailable.
Their statistical content, dimensions and chart design are reproduced, but small
font-size, spacing and positioning differences remain. The existing approved PNGs
and SVGs have been preserved unchanged.

SVG timestamps/element identifiers can differ between runs. Font rendering and
library versions can also affect appearance across machines. This script provides
reproducible data-driven charts; it does not promise byte-identical exports of all
historical graphics. No new dependencies were installed. Keep test exports outside
the repository and retain the approved graphics for the final presentation.
