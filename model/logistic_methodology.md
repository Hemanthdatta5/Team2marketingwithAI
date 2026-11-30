# Logistic regression methodological decisions

The primary analysis will use a single temporal snapshot with six months of purchasing history and a 90-day future outcome period for identifiable, recently active customers. Its objective is to identify and interpret factors associated with repeat purchasing to inform customer retention and targeted marketing. An original binary logistic regression model and an extended model with a theoretically meaningful interaction term will be estimated and compared using the same estimation sample from this snapshot.

The earlier snapshot is retained only as an option for supplementary robustness analysis. Estimating an earlier model or performing temporal predictive validation is not a prerequisite for the primary analysis. Constructing the dependent variable, selecting or creating independent variables, choosing the interaction, and estimating models remain separate future tasks.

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

The 2,807 customers constitute the exploratory eligible cohort, not a guaranteed final estimation sample. Any later sample requirements will need to be documented and applied consistently to both models; none are imposed here.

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

Both models will address the same primary snapshot and use the same eventual dependent-variable definition and estimation sample. The extended model will retain the original model's terms, definitions, coding, and transformations and add a theoretically meaningful interaction term. The interaction is intended to examine whether an association differs according to another characteristic, rather than to select a specification solely because it improves statistical significance or fit. Neither its constituent variables nor any other predictors are selected here.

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

This update revises methodology documentation only. The cleaned dataset, analysis scripts, and existing outputs remain unchanged. Dependent-variable construction, independent-variable selection and creation, transformations, selection of a theoretically meaningful interaction, and regression estimation will be addressed separately.
