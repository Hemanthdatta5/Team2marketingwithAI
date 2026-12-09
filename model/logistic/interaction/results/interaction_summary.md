# Recency × Frequency interaction: consolidated analytical summary

## 1. Purpose and model specification

The interaction examines whether the association between purchasing inactivity and subsequent repeat
purchasing differs with historical purchase frequency. It extends the original logistic model by
retaining all five predictors and adding only the recency–frequency product.

Both models use the same **2,807 identifiable customers**, verified by exact customer IDs and
outcomes: 1,693 repeat purchasers and 1,114 non-repeat purchasers. Purchasing characteristics refer
to March 1–August 31, 2011; the outcome is at least one qualifying purchase during September
1–November 29, 2011. No observed purchase within this 90-day window does not imply permanent churn.

Let R denote recency in days, F qualifying invoice frequency, A average order value, V merchandise
product variety, and T observed tenure in days. Define R_c=(R−60)/30 and F_c=F−3. The complete
estimated model is:

```text
Y_i | X_i ~ Bernoulli(p_i)

log[p_i/(1−p_i)] = −1.127126
                  −0.202542 R_ci
                  +0.318840 F_ci
                  +0.103655 ln(A_i)
                  +0.271640 ln(V_i)
                  +0.031070 (T_i/30)
                  −0.046324 R_ci F_ci
```

Coefficients above are rounded for presentation. Logs are natural without offsets; 30-day units are
not calendar months. Tenure uses available qualifying history before September 1, 2011 and is not
actual relationship age. Centering makes the recency main coefficient applicable at **three
invoices** and the frequency main coefficient applicable at **60 days recency**. Centering changes
reference interpretation, not fitted values. The intercept additionally assumes A=1, V=1 and T=0 and
is not a representative customer baseline.

Estimation used unpenalized Bernoulli maximum likelihood with a logit link, model-based standard
errors and Wald inference. Saved fit statistics are log-likelihood **−1604.130038**, McFadden
pseudo-R² **0.149236**, AIC **3222.260076**, and BIC **3263.839177**. Pseudo-R² is not variance
explained, and these in-sample statistics do not establish predictive validity. [Estimation
report](interaction_model_report.txt)

## 2. Statistical findings

The interaction estimate is **−0.046324** (SE 0.029199; z=−1.586; p=0.1126; 95% CI **−0.103554 to
0.010905**). Each additional invoice shifts the per-30-day recency log-odds slope downward by this
amount; equivalently, each additional 30 recency days reduces the per-invoice slope by the same
amount. The negative direction suggests stronger inactivity association at higher frequency within
this specification, but the uncertainty includes zero and a small positive value. It neither
establishes differential sensitivity nor proves identical associations.

Conditional odds ratios hold the remaining predictors constant:

| Conditional association | Odds ratio (95% CI) | Change in odds | p-value |
|---|---:|---:|---:|
| Recency +30 days, F=1 | 0.8959 (0.8456–0.9492) | −10.41% | 0.000194 |
| Recency +30 days, F=3 | 0.8167 (0.7332–0.9096) | −18.33% | 0.000232 |
| Recency +30 days, F=6 | 0.7107 (0.5422–0.9315) | −28.93% | 0.0134 |
| Frequency +1 invoice, R=30 | 1.4408 (1.3264–1.5649) | +44.08% | <0.001 |
| Frequency +1 invoice, R=60 | 1.3755 (1.2588–1.5031) | +37.55% | <0.001 |
| Frequency +1 invoice, R=90 | 1.3133 (1.1598–1.4870) | +31.33% | <0.001 |

All six conditional associations exclude no association at 5%, but **significant conditional slopes
do not establish significant differences between slopes**. That distinction is central to
interpreting the inconclusive product coefficient. Odds changes are neither percentage-point
probability changes nor equal relative probability changes. [Conditional odds-ratio
report](conditional_odds_ratios/conditional_odds_ratio_report.txt)

Predictions use the exact original-analysis medians: **AOV=286.7966666666667, variety=26 and
tenure=463 days**. At recencies 30, 60 and 90 days, the six better-supported profiles yield
probabilities of **57.35%, 54.64%, 51.91%** for one invoice and **73.62%, 69.51%, 65.05%** for three
invoices. These are hypothetical adjusted probabilities, not observed group repeat rates. The
[primary plot](probability_contrasts/primary_supported_profiles.png) displays these profiles and
pointwise intervals; the [supplementary plot](probability_contrasts/supplementary_all_profiles.png)
distinguishes support limitations across all 15 profiles.

Recency contrasts are later minus earlier probability. Differences in changes subtract the
one-invoice change from the three-invoice change; negative values indicate a larger estimated
decline at three invoices. Values below are percentage points.

| Recency interval | Change at F=1 (95% CI) | Change at F=3 (95% CI) | Difference in changes (95% CI) | Difference p-value |
|---|---:|---:|---:|---:|
| 30→60 days | −2.71 (−4.10, −1.31) | −4.12 (−6.34, −1.89) | −1.41 (−3.89, 1.08) | 0.266 |
| 60→90 days | −2.73 (−4.17, −1.30) | −4.45 (−7.01, −1.89) | −1.72 (−4.49, 1.06) | 0.225 |
| 30→90 days | −5.44 (−8.27, −2.61) | −8.57 (−13.35, −3.79) | −3.13 (−8.38, 2.13) | 0.243 |

The three-versus-one-invoice probability differences are **16.27 points** at 30 days (95% CI
12.44–20.10), **14.86** at 60 days (10.79–18.94), and **13.15** at 90 days (7.35–18.94); all
p<0.001. Individual recency declines and frequency differences are supported under the fitted model,
but **all three differences in recency changes remain inconclusive**.

Confidence intervals for probabilities were constructed on the log-odds scale and transformed back.
Conditional slopes and probability contrasts used the full covariance matrix; contrast inference
used the delta method, including covariance between probabilities. Tests and intervals are pointwise
and exploratory, not adjusted across the analytical sequence. They do not incorporate
model-selection or misspecification uncertainty. [Complete contrast
results](probability_contrasts/probability_contrasts_both_models.csv)

## 3. Model reliability and limitations

**Numerical stability:** The primary fit converged in seven iterations without fitting warnings. The
design is full rank, coefficients and standard errors are finite, and the symmetric
positive-definite covariance agrees with inverse Fisher information. The standardized score is near
zero. Linear-programming checks found no complete or quasi-complete separation. These establish
successful numerical estimation, not correct specification.

**Multicollinearity:** VIFs are 3.31 for recency, 11.85 for frequency, 9.92 for the product, and
1.06–1.72 for the remaining predictors. The product materially increases dependence between terms.
Centering clarifies references but cannot remove dependence arising from skewed purchasing behavior.
These VIFs caution against precise separation of slopes; they are not automatic grounds for deleting
required main effects.

**Joint support:** Only three customers have frequency ≥6 and recency >90 days. No customer has
frequency ≥4 beyond 120 days, or frequency ≥11 beyond 60 days. Six-invoice recencies end at 104
days; their median product variety is 77, substantially above the fixed overall median of 26.
Consequently, all six-invoice fixed-control profiles are sparse, and their 120/150-day profiles are
extrapolations. Three-invoice profiles at 120/150 days are sparse. One-invoice profiles retain
broader local support throughout. The six emphasized profiles provide better support, not immunity
from specification error.

**Influence:** Maximum leverage is 0.0384 and Cook's distance 0.0334. Customer 17504 (seven
invoices, recency 107, no repeat purchase) particularly affects the interaction; customers 18073 and
16180 are influential frequent, recently active non-repeaters. Targeted single/joint omissions used
2,806 or 2,804 customers, retained negative interaction estimates (approximately −0.0367 to
−0.0539), and produced p-values of 0.068–0.214. Every interval included zero. Direction and the 5%
conclusion survived these checks, but magnitude and precision remain sensitive; limited checks do
not establish exhaustive robustness. All 2,807 customers remain in the primary model.

**Functional form:** The joint main-effect curvature diagnostic gave p=0.0412. No individual
main-effect curvature test rejected after Holm adjustment across five tests; recency and frequency
adjusted p-values were 0.324 and 0.529. The exploratory nonlinear-moderation diagnostic gave
p=0.00841. These findings leave material concerns about the simple bilinear form. Auxiliary fits
were diagnostic exercises, not selected replacements. Their results neither identify a correct
alternative nor establish causal moderation.

The model is computationally usable for cautious interpretation, but it has not demonstrated
functional-form adequacy or robust interaction evidence. Missing-ID selection, incomplete histories,
retained extremes, a single seasonal cohort, prior same-sample exploration and lack of independent
predictive validation further limit generalization. [Diagnostic
report](diagnostics/diagnostic_report.txt)

## 4. Potential marketing implications

The supported conditional findings associate more recent purchasing and greater historical frequency
with higher repeat-purchase propensity at the evaluated profiles. These characteristics can inform
retention monitoring and hypotheses about when to investigate a customer's purchasing lapse.

The apparent larger decline among three-invoice profiles is an **exploratory behavioral
hypothesis**, not established differential sensitivity. It does not show that frequent customers
respond more strongly to reminders or incentives. The uncertain interaction, inconclusive
differences in changes and specification concerns preclude that claim.

Repeat propensity is distinct from incremental response to an intervention: high-propensity
customers may return without an offer, and low-propensity customers may not be persuadable.
Targeting requires validation of incremental response, costs and margins. Propensity also does not
establish customer profitability or lifetime value. Statistical significance alone does not
establish managerial importance, and sparse extrapolated profiles should not anchor campaign rules.

## 5. Preliminary conclusion

Adding the interaction made the conditional recency and frequency associations explicit and exposed
where support and functional-form assumptions matter. Both models retain the broad pattern of higher
estimated repeat propensity with recent and frequent purchasing. The extension suggests a narrowing
frequency gap as inactivity increases, but the evidence for differential associations remains
inconclusive.

The completed descriptive comparison found a maximum probability difference of 3.14 points among the
six emphasized profiles, at three invoices and 90 days. Whether that difference matters
operationally depends on the decision context. The original model itself produces probability-scale
differences in changes despite having no product term: nonlinear inverse-logit transformation makes
probability slopes depend on baseline risk. Nonparallel probability lines are therefore not
equivalent to log-odds interaction evidence.

The subsequent formal comparison should weigh incremental fit against added complexity, interaction
uncertainty, effect sizes and practical relevance, joint support, influence sensitivity, and the
unresolved functional-form concerns. Both models use the same sample; neither constitutes
independent predictive validation. A coefficient significance threshold or a single fit statistic
should not determine the decision alone.

**No preferred model is selected and neither model is claimed superior.** This summary consolidates
existing evidence only; no models were refitted, new statistical analyses performed, or prior
analytical outputs modified.
