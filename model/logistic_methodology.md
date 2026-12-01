# Logistic regression methodological decisions

The primary analysis will use a single temporal snapshot with six months of purchasing history and a 90-day future outcome period for identifiable, recently active customers. Its objective is to identify and interpret factors associated with repeat purchasing to inform customer retention and targeted marketing. An original binary logistic regression model and an extended model with a theoretically meaningful interaction term will be estimated and compared using the same estimation sample from this snapshot.

The earlier snapshot is retained only as an option for supplementary robustness analysis. Estimating an earlier model or performing temporal predictive validation is not a prerequisite for the primary analysis. The dependent variable and candidate features have now been constructed, and the mixed specification has been adopted and estimated as the original model. The agreed centered recency–frequency interaction has now been estimated as an initial extension; detailed interpretation, diagnostics and formal comparison remain separate future tasks.

## Selected primary snapshot

The following counts and rates come from the existing exploratory comparison, not newly constructed modeling data. Eligibility in that comparison required at least one qualifying invoice during the relevant observation period.

| Item | Primary snapshot for both models |
|---|---|
| Observation period | March 1–August 31, 2011 |
| Prediction point | September 1, 2011 |
| Outcome period | September 1–November 29, 2011 |
| Eligible customers | 2,807 |
| Customers with an observed qualifying outcome purchase | 1,693 (60.31%) |
| Customers without an observed qualifying outcome purchase | 1,114 (39.69%) |
| Main role | Interpret associations using an original model and an interaction extension |

Dates in the table are inclusive. Observation ends immediately before midnight on September 1; the outcome runs from September 1 inclusive to November 30 exclusive, exactly 90 days. It has complete calendar follow-up within the recorded dataset, which ends December 9, 2011 at 12:50. December 2011 is not treated as a complete month. Calendar coverage does not independently establish exhaustive transaction capture.

All 2,807 eligible customers are retained in the estimated original model, with complete model variables and unique Customer IDs. The interaction model uses this same estimation sample, with exact customer-ID and outcome agreement verified.

The exploratory counts use the previously agreed provisional event rules: identifiable customers, distinct invoice numbers, earliest timestamp per invoice, and positive invoice totals. Positive-value invoices may contain zero-price lines; entirely zero-value invoices do not qualify. Distinct same-day invoices, repeated business records, and extreme values are retained. The numerical results depend on these rules. [Source: candidate comparison](../explore/customer_id_review_20261130_060453_614830/candidate_period_summary.csv).

## Why six months of observation

Six months aligns eligibility with the intended population of recently active customers. Twelve months would admit customers whose most recent observed purchase lies further in the past, changing the population rather than merely supplying more information about the same customers.

At the selected September cutoff, twelve months would include 4,323 customers instead of 2,807. Across the ten common exploratory cutoffs, twelve months added 757–1,608 eligible customers. Greater coverage is useful for studying annual or infrequent buyers, but that broader population is not the selected focus. The six-month cohort contains substantial numbers of customers in both observed outcome groups.

Six months also permits more earlier snapshots if supplementary robustness analysis is pursued: the first feasible monthly cutoff is June 2010, compared with December 2010 for twelve months. This is a secondary advantage; alignment with recently active customers is the main justification. Its trade-off is less coverage of annual purchasing cycles and greater sensitivity to the seasons included in the history window. It is not established as statistically optimal. [Source: matched-cutoff and validation comparisons](../explore/customer_id_review_20261130_060453_614830/candidate_period_report.txt).

## Why a 90 day outcome

Ninety days accommodates slower purchasing cycles and matches the selected managerial objective of retention over approximately a quarter. Thirty days emphasizes immediate returns; sixty days provides faster feedback but misses some purchases occurring later within the selected quarterly horizon. A 90-day period is a fixed number of days, not necessarily three complete calendar months.

The earlier exploratory interval analysis found a median of 25.03 days between consecutive observed invoices. Of those observed intervals, 54.81% were within 30 days, 74.19% within 60 days, and 82.81% within 90 days. These percentages describe 30,738 purchase intervals contributed by 4,234 customers with multiple observed invoices. Frequent purchasers contribute more intervals, single-invoice customers contribute none, and long intervals may be unobserved near the dataset boundaries. That descriptive analysis also retained zero-value invoices, unlike the later candidate-period comparison. The interval percentages provide purchasing-cycle context; they are not customer-level repeat-purchase probabilities. [Source: customer behavior report](../explore/customer_id_review_20261130_060453_614830/customer_behavior_report.txt).

The candidate-period customer rates answer a different question: among customers eligible at a particular cutoff, what fraction had a qualifying purchase in the ensuing window? For the earlier six-month cohort, rates were 27.56%, 41.75%, and 49.26% over 30, 60, and 90 days. For the later cohort, they were 32.38%, 48.49%, and 60.31%. Each customer contributes once to a given cohort rate. Extending the horizon captures additional returns, but delays evaluation and requires more follow-up. The choice rests on the retention question and purchasing-cycle coverage, not solely on obtaining balanced classes. No observed purchase within 90 days does not mean permanent churn.

## Original model and interaction extension

Both models will address the same primary snapshot and use the constructed repeat_purchase outcome and the same 2,807-customer estimation sample. The extended model retains all five original predictors and their transformations, centers recency at 60 days and frequency at 3 invoices, and adds only their product as specified below. The interaction is intended to examine whether an association differs according to another characteristic, rather than to select a specification solely because it improves statistical significance or fit. The selected interaction investigates whether the association of purchasing inactivity with repeat purchase differs by historical purchase frequency. Initial estimation is documented below; no alternative interactions were tested.

Holding the estimation sample constant makes differences between the models attributable to the specification change rather than changes in which customers are analyzed. Any later exclusions or missing-data decisions must therefore yield one common sample for both models. The eventual comparison should consider substantive interpretation, uncertainty, and model fit together; it should not rely only on whether a coefficient crosses a significance threshold. Interaction interpretation must account for the nonlinear relationship between logistic regression coefficients and predicted probabilities.

No random training and testing split will be used for the primary explanatory analysis. Both models will use the common estimation sample to assess associations. This preserves available information for estimation, but fit on that sample must not be presented as independent evidence of predictive performance. Future predictors must use only information available before September 1, 2011; the future outcome window must not contribute to their construction.

## Optional earlier snapshot robustness analysis

The earlier snapshot remains available with observation from December 1, 2010 through May 31, 2011, a June 1 prediction point, and outcome from June 1 through August 29, 2011. The existing exploration identified 2,714 eligible customers, of whom 1,337 (49.26%) had a qualifying outcome purchase and 1,377 (50.74%) did not.

If pursued, this supplementary analysis can examine whether the primary findings remain similar under a different period using consistent definitions and comparable specifications. It is not a second mandatory primary snapshot or a required earlier-first estimation sequence. Any later decision to perform temporal predictive validation would need its own protocol that avoids tuning on the evaluation outcomes. No supplementary model is specified or estimated at this stage.

## Methodological limitations

**Seasonality and customer composition.** Activity rose in autumn and peaked in November in both observed years. The later outcome includes that higher-activity season, whereas the earlier outcome covers summer. Nevertheless, the increase from 49.26% to 60.31% cannot be attributed entirely to seasonality. The eligible populations differ, and purchasing patterns, business conditions, and data coverage may also change. These descriptive comparisons do not isolate the contribution of each factor.

**Same sample and potential temporal overlap.** The original and extended models deliberately use the same customers and outcomes, so their comparison is not an independent replication. If the earlier snapshot is used, customers may qualify in both periods; overlap has not been quantified for these cohorts. Their observation windows overlap during March–May 2011, and earlier outcome transactions fall within the later observation window. That chronology is compatible with using information available at each cutoff, but any temporal comparison must acknowledge dependence rather than assume independent customer samples.

**Limited temporal coverage and prior exploration.** Data span December 2009 to early December 2011. A single primary snapshot cannot establish stability across seasons, years, or economic conditions. An optional earlier comparison would add context but would not establish broad temporal generalizability. The primary snapshot has already informed exploratory comparisons and period selection and will be used for estimation; it is not an untouched holdout. The explanatory analysis alone does not establish out-of-sample predictive performance.

**Selection and incomplete histories.** Missing Customer IDs occur in 22.79% of line records and are associated with observable purchasing differences. Results therefore concern identifiable customers meeting the selected activity requirement, not all customers. Their histories may still omit purchases recorded without IDs. First observed purchases need not be first-ever purchases, and behavior outside the recorded period is unavailable. Missing IDs are not evidence of guest status.

**Measurement and interpretation.** Retained repeated lines and extreme values may affect spending-related summaries; their validity remains unresolved. The cleaned file does not establish subsequent returns for large purchases. Consistent rules improve comparability but do not eliminate measurement problems. Logistic regression will estimate conditional associations, not causal effects of marketing actions. Managerial interpretation should distinguish observed associations from evidence that intervening on a factor would change repeat purchasing.

## Preserved exploratory evidence and remaining work

The existing [exploration script](../explore/logistic_explore.py), [84 candidate combinations](../explore/customer_id_review_20261130_060453_614830/candidate_period_summary.csv), [candidate report](../explore/customer_id_review_20261130_060453_614830/candidate_period_report.txt), [repeat-rate plot](../explore/customer_id_review_20261130_060453_614830/candidate_repeat_rates.png), and [customer-coverage plot](../explore/customer_id_review_20261130_060453_614830/candidate_customer_coverage.png) remain the exploratory record. Their provisional recommendations describe the earlier stage; the selected decisions above govern the next stage.

The original model has now been estimated as documented below. The cleaned dataset, customer features, outcomes, and previous analytical outputs are preserved. The agreed recency–frequency interaction has now been estimated. Conditional interpretation and formal model comparison remain future work.


## Adopted original logistic regression model

The selected mixed specification is now the original model, estimated by unpenalized
Bernoulli maximum likelihood with a logit link on all 2,807 customers. Standard errors
are model-based; z-tests and 95% intervals use asymptotic Wald inference. There is no
random split, observation removal, or interaction in this model.

With Y = repeat_purchase, R = recency in calendar days, F = distinct qualifying
observation invoices, A = average order value, V = merchandise product variety, and
T = observed tenure in calendar days:

`Y_i | X_i ~ Bernoulli(p_i)`

`log[p_i/(1-p_i)] = beta_0 + beta_R*(R_i/30) + beta_F*F_i + beta_A*ln(A_i) + beta_V*ln(V_i) + beta_T*(T_i/30)`

Logs are natural with no offsets. The fitted equation is:

`logit(p_i) = -1.88111819 - 0.12654966*(R_i/30) + 0.35207242*F_i + 0.11048191*ln(A_i) + 0.26403850*ln(V_i) + 0.03122919*(T_i/30)`

Thirty-day units improve interpretation without changing linearity; they are not
calendar months. All features use the observation window except tenure, which uses
qualifying history from December 1, 2009 through August 31, 2011. Tenure measures
first observed purchase, not the true beginning of the relationship.

### Selection justification and remaining uncertainty

The mixed model preserves raw frequency because the fully transformed model's
log-frequency showed omitted curvature (Holm p=0.00180). Raw AOV showed curvature
in the raw model (Holm p=0.0321), whereas log-AOV is a plausible proportional-scale
representation. Log-variety is also plausible. Recency and tenure remain linear in
30-day units. Transformations are justified by conditional functional-form evidence
and interpretation, not solely by predictor skewness.

Mixed log-likelihood is -1605.394831, AIC 3222.789661, BIC 3258.428891, and McFadden
pseudo-R-squared 0.148566. Raw and fully transformed AICs were 3238.006794 and
3237.895862, respectively. These comparisons use the same sample and six parameters;
no likelihood-ratio test compares the non-nested candidates. Mixed omnibus spline
curvature p=0.149, and none of its five predictor tests rejects after Holm correction.
These diagnostics support the choice without establishing the true functional form.
Tenure still merits caution: unadjusted curvature p=0.0269, Holm p=0.134.

Average order value remains included for theoretical relevance: spending per order
represents a distinct aspect of customer purchasing behavior. Its positive estimate
has p=0.0804 and a confidence interval including zero. This is uncertain evidence,
not proof of no association. Previously omitting customers 15098 and 15749 jointly
changed mixed coefficients by at most 0.313 original-model standard errors and moved
log-AOV's p-value to 0.0449. Individual influential-case omissions reached 0.397 SE.
Those were supplementary diagnostics; all customers remain in the adopted model.

The model converged in seven iterations with rank six, no fitting warnings and VIFs
1.057–1.607. Previously completed separation checks found no complete/quasi separation.
The prior maximum leverage was 0.03580 and Cook's distance 0.02654; influence flags
remain reasons for cautious interpretation, not automatic exclusion. These earlier
influence, separation and spline diagnostics are explicitly labeled as reused rather
than newly estimated in the original-model output.

Conditional on the other predictors, recency has a negative association and frequency,
product variety and observed tenure positive associations with repeat purchasing
(all p<0.001). Log-AOV is positive but not significant at 5%. Coefficients describe
log-odds, not probability-point changes. They do not establish that marketing actions
changing these characteristics would cause repeat purchasing. Same-sample specification
exploration, missing-ID selection, seasonality, incomplete histories, retained extreme
values and potential omitted factors limit inference and generalization.

### Original model artifacts and verification

- [Original model report](original_logistic_results/original_model_report.txt)
- [Coefficient table](original_logistic_results/coefficients.csv)
- [Fit metrics](original_logistic_results/model_fit.csv)
- [Verification against the mixed review](original_logistic_results/comparison_with_mixed_review.csv)
- [Original-only execution script](logistic_original.py): run `.venv/bin/python model/logistic_original.py`;
  refuses to overwrite `original_logistic_results`.
- [Preserved preliminary report](preliminary_logistic_results/preliminary_model_report.txt)
- [Preserved mixed review](mixed_logistic_results/mixed_model_review_report.txt)

The new original fit matches the saved mixed estimates and fit metrics within absolute
and relative tolerances of 1e-10. Protected-data and previous-output checksums were
verified unchanged. Only the adopted original model was estimated in this run; no
odds ratios, separate prediction analysis, average marginal effects, new case-omission
fits, or interaction models were calculated. Inverse-logit evaluations internal to
maximum-likelihood optimization are intrinsic to estimation, not a prediction analysis.


## Initial centered recency–frequency interaction model

The agreed extension uses the same 2,807 customers, repeat_purchase outcome,
March 1–August 31, 2011 observation window, and September 1–November 29, 2011
outcome window as the original model. All five main effects remain included.
Only one interaction is added; no alternative interaction terms were tested.

Define `R_c = (recency - 60)/30`, `F_c = frequency - 3`,
`A = average_order_value`, `V = product_variety`, and `T = customer_tenure`.

`Y_i | X_i ~ Bernoulli(p_i)`

`log[p_i/(1-p_i)] = beta_0 + beta_R*R_ci + beta_F*F_ci + beta_A*ln(A_i) + beta_V*ln(V_i) + beta_T*(T_i/30) + beta_RF*R_ci*F_ci`

Logs are natural without offsets. Centering is a reparameterization and does not
remove either main effect. The recency main coefficient is the association per
30 additional days at frequency 3; the frequency main coefficient is the
association per additional invoice at recency 60 days. The interaction coefficient
measures variation in those slopes on the log-odds scale, not directly on the
probability scale. The intercept also assumes A=1, V=1 and T=0 and is not a
representative customer profile. These remain conditional, noncausal associations.

Estimation uses the same unpenalized Bernoulli maximum likelihood with logit link
and GLM IRLS settings as the original: maxiter=200, tol=1e-10, model-based standard
errors, normal z-tests and pointwise 95% Wald intervals. No train/test split or
customer exclusions were introduced. The model converged in seven iterations
without fitting warnings. Convergence is not a substitute for detailed diagnostics.

Initial fit: N=2,807 (1,693 repeat purchasers and 1,114 non-repeat purchasers),
seven parameters including the intercept, log-likelihood -1604.130038,
McFadden pseudo-R-squared 0.149236, AIC 3222.260076 and BIC 3263.839177.
These statistics are reported without a formal comparison or preferred-model decision.

The interaction estimate is -0.046324 (SE 0.029199, z=-1.586480, p=0.112630;
95% CI -0.103554 to 0.010905). Its negative direction is uncertain: the interval
includes zero and does not establish an interaction at the conventional 5% level.
It also does not establish that the association is identical across frequencies.

Sample verification compared exact CustomerID/outcome pairs with both the saved
outcome dataset and the historical mixed-model customer-level artifact. The
original script used all feature-file rows and its saved results matched that
adopted mixed model. Counts alone were not used as evidence of sample identity.
A new interaction estimation-sample manifest is saved for subsequent analysis.

- [Execution script](logistic_interaction.py): `.venv/bin/python -B model/logistic_interaction.py`;
  refuses an existing output directory.
- [Initial report](interaction_logistic_results/interaction_model_report.txt)
- [Coefficients](interaction_logistic_results/coefficients.csv)
- [Full coefficient covariance](interaction_logistic_results/coefficient_covariance.csv)
- [Fit statistics](interaction_logistic_results/model_fit.csv)
- [Sample verification](interaction_logistic_results/sample_verification.csv)
- [Customer/outcome manifest](interaction_logistic_results/estimation_sample.csv)

The original model was not refitted or changed. No detailed diagnostics,
conditional odds ratios, separate predicted-probability analysis, alternative
interaction estimates or formal model comparisons were performed. Inverse-logit
evaluations internal to likelihood estimation are intrinsic to fitting.
All prior analytical results and inputs were preserved; this methodology document
was intentionally updated after estimation to record the agreed specification.
