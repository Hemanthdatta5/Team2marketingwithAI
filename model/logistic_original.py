"""Estimate the adopted original specification only: python model/logistic_original.py.

Preserves the review scripts/results. No prediction, odds-ratio or marginal-effect
outputs. Bernoulli likelihood optimization necessarily uses the inverse-logit link
internally; no separate prediction analysis is performed.
"""
from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

root = Path(__file__).resolve().parents[1]
output = root / 'model' / 'original_logistic_results'
if output.exists():
    raise FileExistsError(f'Refusing to overwrite completed results: {output}')
source = root / 'logistic_customer_features.csv'
review = root / 'model' / 'mixed_logistic_results'
protected = [source, root / 'logistic_customer_outcomes.csv', root / 'cleaned_outputs' / 'online_retail_II_clean.csv']
protected += list(review.glob('*')) + list((root / 'model' / 'preliminary_logistic_results').glob('*'))
hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected if p.is_file()}
data = pd.read_csv(source, dtype={'CustomerID': 'string', 'country': 'string'}, float_precision='round_trip')
predictors = ['recency', 'frequency', 'average_order_value', 'product_variety', 'customer_tenure']
required = ['CustomerID', 'repeat_purchase'] + predictors
assert len(data) == 2807 and not data.CustomerID.duplicated().any()
assert not data[required].isna().any().any()
assert data.repeat_purchase.isin([0, 1]).all()
assert np.isfinite(data[predictors].to_numpy()).all()
assert data[['average_order_value', 'product_variety', 'frequency']].gt(0).all().all()
x = data[predictors].astype(float).copy()
x[['recency', 'customer_tenure']] /= 30
x[['average_order_value', 'product_variety']] = np.log(x[['average_order_value', 'product_variety']])
x = sm.add_constant(x)
y = data.repeat_purchase.astype(int)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    fitted = sm.GLM(y, x, family=sm.families.Binomial()).fit(maxiter=200, tol=1e-10)
ci = fitted.conf_int()
coefficients = pd.DataFrame({'coefficient': fitted.params, 'standard_error': fitted.bse,
    'z': fitted.tvalues, 'p_value': fitted.pvalues, 'ci_lower': ci[0], 'ci_upper': ci[1]})
n, k = x.shape
# Analytic maximized intercept-only Bernoulli likelihood; no second model fit.
n1 = int(y.sum()); n0 = n - n1
null_ll = n1*np.log(n1/n) + n0*np.log(n0/n)
metrics = pd.DataFrame([{'n': n, 'parameters_including_intercept': k, 'log_likelihood': fitted.llf,
    'AIC': -2*fitted.llf+2*k, 'BIC': -2*fitted.llf+np.log(n)*k,
    'McFadden_R2': 1-fitted.llf/null_ll, 'null_log_likelihood': null_ll}])
vif = pd.DataFrame({'predictor': predictors,
    'VIF': [variance_inflation_factor(x.to_numpy(), j) for j in range(1, k)]})
prior_coefficients = pd.read_csv(review / 'mixed_coefficients.csv', index_col=0, float_precision='round_trip')[coefficients.columns]
prior_metrics = pd.read_csv(review / 'model_comparison.csv', float_precision='round_trip').set_index('model').loc['mixed']
checks = []
for column in coefficients:
    difference = np.max(np.abs(coefficients[column]-prior_coefficients[column]))
    matches = np.allclose(coefficients[column], prior_coefficients[column], rtol=1e-10, atol=1e-10)
    checks.append([column, difference, matches])
for column in ['log_likelihood', 'AIC', 'BIC', 'McFadden_R2']:
    difference = abs(metrics.loc[0, column]-prior_metrics[column])
    checks.append([column, difference, np.isclose(metrics.loc[0, column], prior_metrics[column], rtol=1e-10, atol=1e-10)])
verification = pd.DataFrame(checks, columns=['quantity', 'maximum_absolute_difference', 'matches_previous'])
assert verification.matches_previous.all(), 'Results differ from the retained mixed specification.'
assert fitted.converged and np.isfinite(coefficients.to_numpy()).all()
assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in hashes.items())
# Reuse completed diagnostics without recomputing prediction/influence analyses.
prior_diagnostics = pd.read_csv(review / 'model_diagnostics.csv')
prior_diagnostics = prior_diagnostics.loc[prior_diagnostics.model.eq('mixed'), [
    'model', 'complete_separation', 'quasi_or_complete_separation', 'max_leverage',
    'leverage_above_2p_over_n', 'max_cooks_distance', 'cooks_above_4_over_n',
    'max_abs_DFBETA', 'DFBETA_flag_customers', 'all_influence_measures_finite']]
curvature = pd.read_csv(review / 'functional_form_tests.csv')
curvature = curvature[curvature.model.eq('mixed')]
output.mkdir()
coefficients.to_csv(output / 'coefficients.csv', index_label='term')
metrics.to_csv(output / 'model_fit.csv', index=False)
vif.to_csv(output / 'vif.csv', index=False)
verification.to_csv(output / 'comparison_with_mixed_review.csv', index=False)
prior_diagnostics.to_csv(output / 'previously_verified_influence_separation.csv', index=False)
curvature.to_csv(output / 'previously_verified_functional_form_tests.csv', index=False)
b = fitted.params
report = [
    'FINALIZED ORIGINAL LOGISTIC SPECIFICATION — FULL SAMPLE',
    f'N={n}; repeat_purchase=1: {n1}; repeat_purchase=0: {n0}. No missing model variables or duplicate IDs.',
    'Observation March 1–August 31, 2011; outcome September 1–November 29, 2011.',
    'Y_i | X_i ~ Bernoulli(p_i); log[p_i/(1-p_i)] = beta_0 + beta_R*(R_i/30) + beta_F*F_i + beta_A*ln(A_i) + beta_V*ln(V_i) + beta_T*(T_i/30).',
    'R=recency (calendar days), F=distinct qualifying observation invoices, A=average order value, V=distinct merchandise StockCodes, T=observed customer tenure (calendar days). Natural logarithms; no offsets.',
    f'Estimated logit = {b["const"]:.8f} {b["recency"]:+.8f}*(R/30) {b["frequency"]:+.8f}*F {b["average_order_value"]:+.8f}*ln(A) {b["product_variety"]:+.8f}*ln(V) {b["customer_tenure"]:+.8f}*(T/30).',
    'Unpenalized Bernoulli maximum likelihood via IRLS, model-based standard errors and Wald 95% confidence intervals.',
    coefficients.to_string(), metrics.to_string(index=False),
    f'Current fit: converged={fitted.converged}, iterations={fitted.fit_history["iteration"]}, design rank={np.linalg.matrix_rank(x)}, warnings={[str(w.message) for w in caught]}.',
    'Current predictor VIFs:', vif.to_string(index=False),
    'Comparison with saved mixed specification (relative/absolute tolerance 1e-10):', verification.to_string(index=False),
    'Previously completed diagnostics, reproduced from the mixed review, NOT re-estimated:',
    prior_diagnostics.to_string(index=False), curvature.to_string(index=False),
    'Interpretation, holding all other predictors constant:',
    f'Recency: another 30 days since the last purchase is associated with {abs(b["recency"]):.4f} lower log-odds of repeat purchase (negative association, p={fitted.pvalues["recency"]:.4g}). More recently active customers tend to return.',
    f'Frequency: one additional invoice is associated with {b["frequency"]:.4f} higher log-odds (p={fitted.pvalues["frequency"]:.4g}), consistent with persistence in purchasing activity.',
    f'Average order value: positive log-scale coefficient {b["average_order_value"]:.4f} (p={fitted.pvalues["average_order_value"]:.4g}); the 95% CI includes zero. The evidence does not establish an independent association at 5%, nor demonstrate absence of one. Retained for theoretical relevance.',
    f'Product variety: positive log-scale coefficient {b["product_variety"]:.4f} (p={fitted.pvalues["product_variety"]:.4g}); broader merchandise purchasing is associated with greater repeat-purchase likelihood.',
    f'Tenure: another 30 observed days is associated with {b["customer_tenure"]:.4f} higher log-odds (p={fitted.pvalues["customer_tenure"]:.4g}). This is observed history, not actual relationship duration.',
    'For logged A and V, a change from x1 to x2 changes the linear predictor by beta*ln(x2/x1). These coefficients are not percentage-point changes in probability. Intercept refers to zero frequency and other reference values outside the eligible customer population and has no useful standalone behavioral interpretation.',
    'Selection rationale: mixed improves AIC/BIC by about 15 points over each previous equally sized specification. Raw AOV and fully transformed log-frequency showed omitted-curvature concerns. Mixed omnibus curvature p=0.149 and all Holm-adjusted predictor tests exceed .05; nonrejection does not prove correct form. Logarithms were not selected solely for skewness.',
    'Remaining uncertainty: tenure curvature p=0.0269 before correction, Holm p=0.134. In the prior sensitivity analysis, temporarily omitting 15098 and 15749 changed mixed coefficients by at most 0.313 full-model SE, but log-AOV p changed from 0.0804 to 0.0449. Individual top-case omissions changed coefficients by up to 0.397 SE. All observations remain in this original model; threshold crossings do not resolve the uncertainty.',
    'No causal claims: conditional associations in one selected identifiable-customer cohort and seasonal window may reflect omitted factors, customer composition and incomplete histories. Prior same-sample specification exploration makes inference exploratory rather than independent confirmation. Pseudo-R-squared is not a proportion of variance explained. In-sample fit is not predictive validation.',
    'Source datasets and all preliminary/mixed-review output checksums unchanged. No odds ratios, separate predictions, marginal effects, interaction terms, or case-omission refits were calculated in this run.',
    f'Software: numpy {np.__version__}, pandas {pd.__version__}, statsmodels {sm.__version__}.'
]
(output / 'original_model_report.txt').write_text('\n\n'.join(report)+'\n')
print('\n\n'.join(report))
print(f'\nSaved to {output}')
