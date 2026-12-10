# Supplementary predicted probabilities: all five original predictors

This supplementary illustration uses the retained original five-predictor model, without refitting. All 2,807 customers are retained. The outcome is a qualifying repeat purchase during September 1–November 29, 2011, following the March 1–August 31 observation period.

## Sources and calculations

Paths below are relative to the workspace root:
- `logistic_customer_features.csv`
- `model/logistic/final_model/estimation/coefficients.csv`
- `model/logistic/final_model/marginal_effects/verified_coefficient_covariance.csv`

The design vector is [1, recency/30, frequency, ln(average_order_value), ln(product_variety), customer_tenure/30], ordered as in the saved coefficients. The square roots of covariance diagonal entries were checked against the saved coefficient standard errors. No coefficients or covariance entries were re-estimated.

For each profile, eta = x' beta and p = expit(eta). Probability limits are expit(eta +/- 1.959963984540054 * sqrt(x' V x)). For a contrast, difference = p(to) - p(from); gradient g = p(to)*(1-p(to))*x(to) - p(from)*(1-p(from))*x(from). SE = sqrt(g' V g); confidence limits = difference +/- 1.959963984540054*SE; two-sided p-value = 2*normal_survival(abs(difference/SE)). Contrast results and standard errors are in percentage points. This uses the full covariance, including covariance between predictions, rather than subtracting individual interval endpoints. Tests and intervals are pointwise and exploratory, with no multiplicity adjustment. Reference values are treated as fixed.

## Values, reference profile and saved tables

`selected_predictor_values.csv` records every selected value and rationale; `predictor_distributions.csv` records observed distributions. `reference_profile.csv` records the controls: recency 60, frequency 2, AOV 286.7966666666667, variety 26 and tenure 463. All are medians except recency (a monthly reference near median 56). The AOV, variety and tenure controls match the earlier predicted probability analysis. The three central frequency values and monthly recency values connect to previous scenarios; AOV 200 to 400 and variety 20 to 40 are central doubling comparisons; tenure values illustrate six months, one year, median and longer history.

`predicted_probabilities.csv` includes the complete 16 profiles, logit estimates and logit standard errors, probabilities and interval endpoints. Probabilities are fractions, not percentages. `probability_contrasts.csv` includes 11 contrasts, their direction, standard errors, intervals and p-values. `empirical_support.csv` joins by profile_id. CSV values use 17 significant digits to preserve double-precision numerical results; numerical round-trip checks passed. Repeated reference-profile rows are intentional.

## Empirical support and limitations

Neighborhoods require exactly the profile frequency, recency within 15 days, AOV and variety each within [profile/1.5, profile*1.5], and tenure within 90 days (inclusive). Proportions use denominator 2,807. Counts range from 6 to 15; fewer than 10 is a descriptive limited-support flag, not a formal threshold. Counts of at least 10 are called modest, not strong, support. These broad neighborhoods are not exact matches or validation. All profiles lie within marginal ranges and satisfy tenure >= recency. Product variety endpoints are integers; multiple products can occur in one invoice. A one-invoice observation-period customer can have earlier historical purchases.

This new screen does not replace the earlier support classifications. No marginal extrapolation is required, but five-dimensional support is sparse or modest and interpolation depends on functional form. Model-based intervals do not incorporate uncertainty from misspecification, the selected references or measurement limitations.

## Interpretation and comparison

Recency 30 to 90 days corresponds to -5.89 percentage points; frequency 1 to 3 to +16.26; AOV 200 to 400 to +1.78 (95% CI -0.22 to +3.78; p=0.0807); variety 20 to 40 to +4.23; tenure 180 to 600 to +10.33. All other reported contrasts have p<0.001. AOV remains uncertain. These effects are conditional associations, not causal effects or observed repeat purchase rates. The unequal increments must not be used to rank predictor importance. Nonconstant probability increments can arise from the logistic link without an interaction.

The existing full-sample average discrete changes are -2.51 pp for recency +30, +6.78 for frequency +1, +1.50 for doubled AOV, +3.57 for doubled variety and +0.62 for tenure +30. Differences from these conditional estimates reflect averaging across observed customers rather than fixing a reference profile. The earlier combined recency-frequency patterns remain unchanged (highest among its six better-supported profiles: 73.42% for three invoices and 30-day recency). The main additional value is illustrating breadth and tenure, not identifying a new behavioral mechanism.

Inactivity, frequency, breadth and tenure can inform retention monitoring and segmentation. Cross-selling or earlier contact improving retention remains an intervention hypothesis. Propensity does not measure marketing responsiveness. Tenure is observed history, not necessarily true relationship age. Interpretations remain limited by the single seasonal cohort, incomplete histories, documented merchandise exclusion issue, functional-form assumptions and absence of independent predictive validation. These results retain the existing dataset and agreed model.

## Figure

`model/logistic/presentation_visualizations/original_supplementary_all_predictors.png` and `.svg`: 12 x 5.5 inches, transparent; PNG 3600 x 1650 pixels at 300 DPI. Three panels above and two centered below; shared 0–100% scales; selected original-unit values; pointwise intervals. AOV is gray and dashed to distinguish its uncertain association. The displayed AOV reference is rounded, while calculations retain its exact saved value.
