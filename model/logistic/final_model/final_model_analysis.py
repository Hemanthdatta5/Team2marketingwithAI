"""Logistic workflow with independently selected stages.
No stage runs on import or without --stage. Use --check for read-only prerequisites.
Calculations are preserved from the archived pre-consolidation sources.
"""
from pathlib import Path
import argparse
import os

ROOT = Path(__file__).resolve().parents[3]
LOGISTIC = ROOT / "model/logistic"


# ==================== ESTIMATE ====================
def run_estimate(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_original.py."""
    from pathlib import Path
    import hashlib
    import warnings
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    
    
    output = stage_output
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite completed results: {output}')
    source = root / 'logistic_customer_features.csv'
    review = preliminary_root / 'mixed_results'
    protected = [source, root / 'logistic_customer_outcomes.csv', root / 'cleaned_outputs' / 'online_retail_II_clean.csv']
    protected += list(review.glob('*')) + list((preliminary_root / 'preliminary_results').glob('*'))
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


# ==================== ODDS-RATIOS ====================
def run_odds_ratios(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_odds_ratios.py."""
    from pathlib import Path
    import hashlib
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    
    source = final_root / 'estimation/coefficients.csv'
    output = stage_output
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {output}')
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    coefficients = pd.read_csv(source, index_col='term', float_precision='round_trip')
    changes = [
        ('recency', 'Recency: +30 days', 1.),
        ('frequency', 'Frequency: +1 qualifying invoice', 1.),
        ('average_order_value', 'Average order value: +10%', np.log(1.1)),
        ('average_order_value', 'Average order value: doubling', np.log(2)),
        ('product_variety', 'Product variety: +10%', np.log(1.1)),
        ('product_variety', 'Product variety: doubling', np.log(2)),
        ('customer_tenure', 'Observed tenure: +30 days', 1.)]
    rows = []
    for term, label, delta in changes:
        row = coefficients.loc[term]
        rows.append({'predictor': term, 'change': label, 'coefficient_model_scale': row.coefficient,
            'model_scale_change': delta, 'odds_ratio': np.exp(row.coefficient*delta),
            'ci_lower': np.exp(row.ci_lower*delta), 'ci_upper': np.exp(row.ci_upper*delta),
            'p_value': row.p_value})
    meaningful = pd.DataFrame(rows)
    # Conventional exp(beta) table: log predictors' unit is an e-fold change, not +1 original unit.
    units = {'recency': '+30 days', 'frequency': '+1 qualifying invoice',
        'average_order_value': 'multiply AOV by e (one natural-log unit)',
        'product_variety': 'multiply variety by e (one natural-log unit)', 'customer_tenure': '+30 days'}
    standard = coefficients.loc[list(units), ['coefficient', 'p_value']].copy()
    standard['unit'] = pd.Series(units)
    standard['odds_ratio'] = np.exp(coefficients.loc[list(units), 'coefficient'])
    standard['ci_lower'] = np.exp(coefficients.loc[list(units), 'ci_lower'])
    standard['ci_upper'] = np.exp(coefficients.loc[list(units), 'ci_upper'])
    assert np.isfinite(meaningful[['odds_ratio', 'ci_lower', 'ci_upper']]).all().all()
    assert (meaningful.ci_lower <= meaningful.odds_ratio).all() and (meaningful.odds_ratio <= meaningful.ci_upper).all()
    output.mkdir()
    standard.to_csv(output / 'odds_ratios_per_model_unit.csv', index_label='predictor')
    meaningful.to_csv(output / 'odds_ratios_meaningful_changes.csv', index=False)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    y = np.arange(len(meaningful))
    ax.errorbar(meaningful.odds_ratio, y,
        xerr=[meaningful.odds_ratio-meaningful.ci_lower, meaningful.ci_upper-meaningful.odds_ratio],
        fmt='o', color='#235789', ecolor='#235789', capsize=4)
    ax.axvline(1, color='gray', linestyle='--', linewidth=1)
    ax.set_yticks(y, meaningful.change)
    ax.invert_yaxis()
    ax.set_xscale('log')
    ax.set_xticks([.8, 1, 1.2, 1.4, 1.6], ['0.8', '1.0', '1.2', '1.4', '1.6'])
    ax.set(xlim=(.78, 1.65), xlabel='Adjusted odds ratio (log scale); Wald 95% confidence interval',
           title='Original logistic model: odds of repeat purchase within 90 days')
    ax.grid(axis='x', alpha=.15)
    fig.text(.5, .015, 'All 2,807 customers; other predictors held constant. Intervals are pointwise, not simultaneous.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(output / 'odds_ratio_forest.png', dpi=180)
    plt.close(fig)
    report = [
        'ORIGINAL LOGISTIC MODEL: ODDS-RATIO INTERPRETATION',
        'Source: model/original_logistic_results/coefficients.csv; all 2,807 customers. No refit.',
        'For model-scale change d, OR=exp(beta*d), CI=[exp(lower*d), exp(upper*d)]. For an original-value multiplier k in a logged predictor, d=ln(k), so OR=k**beta. All requested d values are positive. P-values test the original slope=0 and do not change with positive rescaling.',
        'CONVENTIONAL MODEL-UNIT ODDS RATIOS (log predictors use e-fold original-value changes)',
        standard.to_string(),
        'MEANINGFUL ORIGINAL-VALUE CHANGES', meaningful.to_string(index=False),
        'An OR above 1 means higher conditional odds of repeat purchase; below 1 means lower odds; equal to 1 means unchanged odds for that contrast. A 95% interval including 1 is compatible with no association at the conventional two-sided 5% level.',
        'Odds are p/(1-p), not probability p. A relative change in odds is not the same relative change in probability and is not a percentage-point probability change. No probabilities or marginal effects were calculated.',
        'Interpretations hold all four other predictors constant; they are conditional associations, not effects of interventions.'
    ]
    for row in meaningful.itertuples():
        report.append(f'{row.change}: OR={row.odds_ratio:.4f}, 95% CI [{row.ci_lower:.4f}, {row.ci_upper:.4f}], '
                      f'p={row.p_value:.4g}; odds change={100*(row.odds_ratio-1):+.2f}% '
                      f'(CI {100*(row.ci_lower-1):+.2f}% to {100*(row.ci_upper-1):+.2f}%).')
    report += [
        'Marketing interpretation: customers with more recent purchasing, more qualifying invoices, broader merchandise purchasing and longer observed histories tend to have greater repeat-purchase odds. These associations can inform retention hypotheses and customer understanding but do not establish that changing purchase frequency or encouraging product breadth causes return purchases.',
        'AOV: the positive estimate is uncertain (p=0.0804); both meaningful-change intervals include 1. Retain it for theoretical relevance, and avoid claiming either a reliable independent association or proof of no association. Earlier influential-case checks also made its conventional significance fragile.',
        'Statistical significance is not managerial relevance. For example, a small estimated odds change for 30 extra tenure days can be statistically clear, whereas an uncertain spending association can still be substantively relevant. Contrast sizes differ, so the forest plot is not a ranking of predictor importance. Business value would also require intervention costs, outcomes and evidence beyond this observational model.',
        'Product variety is a count: a 10% contrast is a model-based relative comparison; use feasible integer pairs (for example 20 to 22) rather than fractional purchases. Doubling assumes the same log-linear form across the values compared; avoid extrapolating outside observed support. Multiplying variety or AOV does not change the other predictors in these conditional contrasts.',
        'Thirty-day units are not calendar months. Tenure is first observed purchasing history rather than actual relationship duration; its potential curvature and existing influence concerns remain. Same-sample selection and a single seasonal cohort limit generalization. These are pointwise Wald intervals, not adjusted for the prior model-selection process.',
    ]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    report.append('Saved original coefficients unchanged; all files written to a new odds-ratio output directory.')
    (output / 'odds_ratio_report.txt').write_text('\n\n'.join(report)+'\n')
    print(meaningful.to_string(index=False))
    print(f'\nSaved report, tables and forest plot to {output}')


# ==================== PREDICTED-PROBABILITIES ====================
def run_predicted_probabilities(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_predicted_probabilities.py."""
    from pathlib import Path
    from itertools import combinations
    import hashlib
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from scipy.stats import norm
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    
    out = stage_output
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    prior = [p for p in (root / 'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    prior += [root / 'logistic_customer_features.csv', root / 'logistic_customer_outcomes.csv']
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in prior}
    data = pd.read_csv(root / 'logistic_customer_features.csv', dtype={'CustomerID': 'string'}, float_precision='round_trip')
    coef = pd.read_csv(final_root / 'estimation/coefficients.csv', index_col='term', float_precision='round_trip')
    terms = list(coef.index)
    predictors = terms[1:]
    controls = ['average_order_value', 'product_variety', 'customer_tenure']
    assert len(data) == 2807 and not data.CustomerID.duplicated().any()
    assert data[predictors].notna().all().all()
    medians = data[controls].median()
    quartiles = data[controls].quantile([.25, .75])
    central = (data[controls].ge(quartiles.loc[.25]).all(axis=1)
               & data[controls].le(quartiles.loc[.75]).all(axis=1))
    
    # Assess joint support BEFORE calculating any requested probabilities.
    profiles, support = [], []
    for frequency in [1, 3, 6]:
        group = data[data.frequency.eq(frequency)]
        for recency in [30, 60, 90, 120, 150]:
            nearby = data.frequency.eq(frequency) & data.recency.between(recency-15, recency+15)
            n_near, n_central = int(nearby.sum()), int((nearby & central).sum())
            outside = not group.recency.min() <= recency <= group.recency.max()
            flag = ('Outside frequency-specific recency range' if outside else
                    'Sparse joint neighborhood' if n_central < 10 else
                    'Broader local support')
            profiles.append({'recency': recency, 'frequency': frequency, **medians.to_dict()})
            support.append({'frequency': frequency, 'recency': recency,
                'frequency_group_n': len(group), 'group_recency_min': group.recency.min(),
                'group_recency_max': group.recency.max(), 'within_15_days_n': n_near,
                'within_15_days_and_controls_in_overall_IQR_n': n_central,
                'outside_group_recency_range': outside, 'support_flag': flag})
    support = pd.DataFrame(support)
    profiles = pd.DataFrame(profiles)
    
    # Apply precisely the adopted transformations in the saved coefficient order.
    x = data[predictors].astype(float).copy()
    s = profiles[predictors].astype(float).copy()
    for frame in [x, s]:
        frame[['recency', 'customer_tenure']] /= 30
        frame[['average_order_value', 'product_variety']] = np.log(frame[['average_order_value', 'product_variety']])
        frame.insert(0, 'const', 1.)
    x, s = x[terms].to_numpy(), s[terms].to_numpy()
    beta = coef.coefficient.to_numpy()
    # Recover covariance at the SAVED MLE; no optimizer, model fit, or updated beta.
    eta_original = x @ beta
    weights = expit(eta_original) * expit(-eta_original)
    information = x.T @ (weights[:, None] * x)
    covariance = np.linalg.solve(information, np.eye(len(beta)))
    covariance = (covariance + covariance.T) / 2
    recovered_se = np.sqrt(np.diag(covariance))
    assert np.allclose(recovered_se, coef.standard_error, rtol=1e-6, atol=1e-9)
    se_check = pd.DataFrame({'saved_SE': coef.standard_error, 'recovered_SE': recovered_se,
        'absolute_difference': np.abs(recovered_se-coef.standard_error)})
    eta = s @ beta
    se_eta = np.sqrt(np.einsum('ij,jk,ik->i', s, covariance, s))
    z = norm.ppf(.975)
    probabilities = expit(eta)
    results = profiles.copy()
    results['linear_predictor'] = eta
    results['linear_predictor_SE'] = se_eta
    results['probability'] = probabilities
    results['ci_lower'] = expit(eta-z*se_eta)
    results['ci_upper'] = expit(eta+z*se_eta)
    results['support_flag'] = support.support_flag
    assert np.isfinite(results.select_dtypes('number')).all().all()
    assert (results.ci_lower <= results.probability).all() and (results.probability <= results.ci_upper).all()
    
    # Finite conditional contrasts, NOT average marginal effects.
    contrasts = []
    for kind, fixed, varying in [('recency', 'frequency', 'recency'), ('frequency', 'recency', 'frequency')]:
        for value, group in results.groupby(fixed):
            for a, b in combinations(group.sort_values(varying).index, 2):
                diff = probabilities[b]-probabilities[a]
                gradient = probabilities[b]*(1-probabilities[b])*s[b] - probabilities[a]*(1-probabilities[a])*s[a]
                se_diff = np.sqrt(gradient @ covariance @ gradient)
                contrasts.append({'contrast_type': kind, 'fixed_variable': fixed, 'fixed_value': value,
                    'from_value': results.loc[a, varying], 'to_value': results.loc[b, varying],
                    'difference_pp': 100*diff, 'ci_lower_pp': 100*(diff-z*se_diff),
                    'ci_upper_pp': 100*(diff+z*se_diff),
                    'limited_support_endpoint': any(results.loc[i, 'support_flag'] != 'Broader local support' for i in [a, b])})
    contrasts = pd.DataFrame(contrasts)
    
    out.mkdir()
    results.to_csv(out / 'predicted_probabilities.csv', index=False)
    support.to_csv(out / 'profile_support.csv', index=False)
    contrasts.to_csv(out / 'probability_differences.csv', index=False)
    se_check.to_csv(out / 'covariance_verification.csv', index_label='term')
    pd.DataFrame(covariance, index=terms, columns=terms).to_csv(out / 'recovered_coefficient_covariance.csv', index_label='term')
    pd.DataFrame(s, columns=terms).to_csv(out / 'scenario_design_matrix.csv', index=False)
    data.groupby('frequency')[['recency']+controls].quantile([0,.25,.5,.75,1]).loc[[1,3,6]].to_csv(out / 'frequency_group_profile_quantiles.csv')
    pd.DataFrame({'median': medians, 'q25': quartiles.loc[.25], 'q75': quartiles.loc[.75]}).to_csv(out / 'fixed_controls.csv', index_label='variable')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#2364AA', '#D97706', '#228B66']
    for (frequency, group), color in zip(results.groupby('frequency'), colors):
        ax.plot(group.recency, 100*group.probability, color=color, label=f'{frequency} qualifying invoice(s)')
        ax.errorbar(group.recency, 100*group.probability,
            yerr=[100*(group.probability-group.ci_lower), 100*(group.ci_upper-group.probability)],
            fmt='none', ecolor=color, capsize=4)
        for row in group.itertuples():
            marker = 'X' if row.support_flag.startswith('Outside') else 'o'
            ax.scatter(row.recency, 100*row.probability, marker=marker, s=65, zorder=4,
                facecolor=color if row.support_flag == 'Broader local support' else 'white', edgecolor=color, linewidth=1.5)
    ax.set(xlabel='Recency (calendar days since last qualifying purchase)', ylabel='Predicted repeat purchase probability (%)',
        title='Original logistic model: conditional 90-day repeat purchase probabilities', ylim=(0, 100), xticks=[30,60,90,120,150])
    ax.grid(alpha=.18)
    ax.legend(loc='lower left')
    fig.text(.5, .075, 'Fixed AOV = 286.796667; variety = 26; observed tenure = 463 days. Bars: pointwise 95% CIs.', ha='center', fontsize=9)
    fig.text(.5, .04, 'Hollow circles: sparse joint support. X: outside frequency-specific recency range. Lines connect requested profiles.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.11,1,1))
    fig.savefig(out / 'predicted_probabilities.png', dpi=180)
    plt.close(fig)
    
    pretty = results[['frequency','recency','probability','ci_lower','ci_upper','support_flag']].copy()
    pretty[['probability','ci_lower','ci_upper']] *= 100
    report = [
    'ORIGINAL LOGISTIC MODEL — CONDITIONAL PREDICTED PROBABILITIES',
    'All results use saved full-precision coefficients. No model was fitted; specification and 2,807-customer estimation sample unchanged.',
    'Observation: March 1–August 31, 2011. Predicted outcome: qualifying repeat purchase September 1–November 29, 2011 (90 days).',
    'FIXED SAMPLE MEDIANS\n'+medians.to_string(float_format=lambda v: f'{v:.9f}'),
    'Transformations: recency/30; raw frequency; ln(AOV); ln(variety); tenure/30. Natural logs, no offsets. Fixed transformed values: '+str(dict(zip(controls, [np.log(medians.average_order_value),np.log(medians.product_variety),medians.customer_tenure/30]))),
    'SUPPORT ASSESSMENT (performed before predictions)\n'+support.to_string(index=False),
    'Nearby means exact requested frequency and recency within +/-15 days inclusive. Joint neighborhood additionally requires all three controls within their overall sample interquartile ranges. Fewer than 10 joint neighbors is a descriptive sparsity flag, not a statistical cutoff or guarantee of invalidity. These broad neighborhoods do not establish dense support at the exact median vector; adjacent windows can overlap. Exact continuous-value matches are not required.',
    'All profiles are logically possible: tenure 463 exceeds recency, variety 26 is an integer, and multiple distinct invoices can occur on the same day. However, logical feasibility and univariate ranges do not imply joint empirical support.',
    'Frequency 1: all requested recencies have broader local support. Frequency 3: 120 days has 14 nearby customers and 4 joint neighbors; 150 days has 3 nearby and 0 joint neighbors. Frequency 6: only 75 customers total, recency range 1–104 days, with 44/12/4 nearby at 30/60/90 days and none at 120/150. No requested frequency-6 neighborhood has all controls in the overall IQRs. This is limited support, not proof of impossibility.',
    'Frequency-6 medians are recency 27, AOV 290.245, variety 77, tenure 587. Overall median variety 26 is below that group’s first quartile 55.5, and tenure 463 is below its median. The fixed-control six-invoice profiles should not be described as typical six-invoice customers.',
    'ALTERNATIVES: For a comparison with better observed support and identical controls, prioritize frequencies 1 and 3 at recencies 30, 60 and 90. For a separate representative six-invoice illustration, consider recency 27–30 with its group medians (AOV 290.245, variety 77, tenure 587), subject to a new joint-support assessment. Changing controls would change the estimand and would not isolate frequency. Do not use 120/150 days as representative six-invoice profiles. All 15 requested scenarios are retained here; no alternative predictions were substituted or calculated.',
    'PROBABILITIES AND POINTWISE 95% CONFIDENCE INTERVALS (percent)\n'+pretty.to_string(index=False, float_format=lambda v:f'{v:.3f}'),
    'UNCERTAINTY: The saved artifacts do not include a full coefficient covariance matrix. Recover model-based covariance V=(X^T W X)^(-1) using all original design rows and saved beta, W_ii=p_i(1-p_i). No optimization or coefficient update occurs. Recovered diagonal standard errors match saved SEs with rtol=1e-6 and atol=1e-9; see covariance_verification.csv. For scenario vector s, eta=s^T beta and SE(eta)=sqrt(s^T V s). CI=expit(eta +/- 1.959964*SE(eta)). This logit-scale Wald interval remains inside [0,1]. It is a confidence interval for the conditional mean probability, not a prediction interval for an individual binary outcome.',
    'Intervals condition on the chosen profiles, sample medians and specification. They do not account for prior model selection, uncertainty in estimating medians, missing-ID selection, measurement error or misspecification. Narrow intervals in sparse/extrapolated profiles do not establish reliability. Intervals are pointwise, not simultaneous across 15 profiles.',
    'PROBABILITY DIFFERENCES (percentage points; higher requested value minus lower)\n'+contrasts.to_string(index=False, float_format=lambda v:f'{v:.3f}'),
    'Difference intervals use the joint delta method: gradient g=p_b(1-p_b)s_b-p_a(1-p_a)s_a; SE(delta)=sqrt(g^T V g). CI=100*(delta +/- 1.959964*SE(delta)). This accounts for shared coefficient uncertainty; endpoints of separate probability CIs are not subtracted. These are finite conditional contrasts, not average marginal effects; no multiplicity adjustment is applied.',
    'INTERPRETATION: Within each frequency, longer recency is associated with lower predicted probability. At each recency, higher frequency is associated with higher predicted probability. The following compact tables quantify all adjacent recency contrasts and all frequency contrasts; the full CSV also contains every nonadjacent recency pair.',
    contrasts[(contrasts.contrast_type=='frequency') | ((contrasts.to_value-contrasts.from_value)==30)].to_string(index=False, float_format=lambda v:f'{v:.3f}'),
    'MARKETING: Recent and frequent buyers have higher conditional return propensity; this can inform retention monitoring and hypotheses for differentiated outreach. A longer lapse among otherwise similar buyers suggests a lower modeled return probability. Prioritize supported profiles when communicating this pattern; the six-invoice long-lapse scenarios require more evidence. Low propensity alone does not identify the customers most responsive to an offer, and high propensity may identify customers who would return without one. Test outreach incrementality, costs and margins before allocating spending. Repeat propensity is not customer lifetime value or profitability; AOV is fixed here and does not measure future profit.',
    'These are hypothetical adjusted model predictions, not observed group repeat rates. The sample observed repeat rate is 1,693/2,807 (60.31%), averaging actual outcomes across heterogeneous customers. Support counts are counts of covariate neighbors, not observed repeat rates. Profiles need not correspond to an actual individual.',
    'NONCAUSAL AND NO INTERACTION CLAIM: These are conditional associations, not effects of making a customer purchase more often or changing elapsed time. The logit model has no interaction. Probability-scale slopes and frequency gaps vary mechanically through the nonlinear inverse-logit even with constant additive logit coefficients; their differences are not evidence of a statistical interaction.',
    'LIMITATIONS: Single seasonal cohort, same-sample specification exploration, no independent predictive validation, missing IDs and incomplete observed tenure, retained extreme values, and uncertain AOV association. Confidence intervals do not resolve sparse support or establish out-of-sample performance.',
    ]
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p,h in hashes.items())
    report.append('Preservation check: prior model files, feature dataset and outcome dataset have unchanged SHA-256 hashes. No AMEs, interaction estimation or model comparison performed.')
    (out / 'predicted_probability_report.txt').write_text('\n\n'.join(report)+'\n')
    print(pretty.to_string(index=False, float_format=lambda v:f'{v:.3f}'))
    print('\nAdjacent recency and frequency differences:')
    print(contrasts[(contrasts.contrast_type=='frequency') | ((contrasts.to_value-contrasts.from_value)==30)].to_string(index=False, float_format=lambda v:f'{v:.3f}'))
    print('\nMaximum saved/recovered SE difference:', se_check.absolute_difference.max())
    print('Saved to',out)


# ==================== MARGINAL-EFFECTS ====================
def run_marginal_effects(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_marginal_effects.py."""
    from pathlib import Path
    import hashlib
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from scipy.stats import norm
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    
    out = stage_output
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    protected = [p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    protected += [root/'logistic_customer_features.csv', root/'logistic_customer_outcomes.csv']
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    data = pd.read_csv(root/'logistic_customer_features.csv', dtype={'CustomerID':'string'}, float_precision='round_trip')
    coef = pd.read_csv(final_root / 'estimation/coefficients.csv', index_col='term', float_precision='round_trip')
    terms = list(coef.index)
    predictors = terms[1:]
    beta = coef.coefficient.to_numpy()
    n = len(data)
    assert n == 2807 and not data.CustomerID.duplicated().any()
    
    def design(frame):
        x = frame[predictors].astype(float).copy()
        x[['recency','customer_tenure']] /= 30
        x[['average_order_value','product_variety']] = np.log(x[['average_order_value','product_variety']])
        x.insert(0, 'const', 1.)
        return x[terms].to_numpy()
    
    x = design(data)
    p = expit(x@beta)
    q = p*expit(-x@beta)
    cov_path = final_root / 'predicted_probabilities/recovered_coefficient_covariance.csv'
    information = x.T@(q[:,None]*x)
    recovered = np.linalg.solve(information, np.eye(len(beta)))
    if cov_path.exists():
        v = pd.read_csv(cov_path, index_col='term', float_precision='round_trip').loc[terms,terms].to_numpy()
        covariance_source = str(cov_path.relative_to(root))
        assert np.allclose(v, recovered, rtol=1e-8, atol=1e-11)
    else:
        v = (recovered+recovered.T)/2
        covariance_source = 'Inverse Fisher information at saved coefficients; no fitting'
    assert np.allclose(np.sqrt(np.diag(v)), coef.standard_error, rtol=1e-6, atol=1e-9)
    assert np.allclose(v,v.T) and np.linalg.eigvalsh(v).min()>0
    zcrit = norm.ppf(.975)
    
    def inference(effect, gradient):
        se = np.sqrt(gradient@v@gradient)
        z = effect/se
        return {'estimate_pp':100*effect, 'SE_pp':100*se,
            'ci_lower_pp':100*(effect-zcrit*se), 'ci_upper_pp':100*(effect+zcrit*se),
            'z':z, 'p_value':2*norm.sf(abs(z))}
    
    units = ['per unit of recency/30', 'per invoice (local derivative)',
             'per unit of ln(AOV)', 'per unit of ln(variety)', 'per unit of tenure/30']
    ame_rows, gradients = [], []
    for j, (term, unit) in enumerate(zip(predictors, units), start=1):
        effect = beta[j]*q.mean()
        gradient = beta[j]*(q[:,None]*(1-2*p[:,None])*x).mean(axis=0)
        gradient[j] += q.mean()
        ame_rows.append({'predictor':term,'model_scale_unit':unit,'n':n,**inference(effect,gradient)})
        gradients.append(('derivative',term,gradient))
    ames = pd.DataFrame(ame_rows)
    
    specs = [('recency','Recency +30 days','add',30),
        ('frequency','Frequency +1 invoice','add',1),
        ('average_order_value','AOV +10%','multiply',1.1),
        ('average_order_value','AOV doubling','multiply',2),
        ('product_variety','Variety +10%','multiply',1.1),
        ('product_variety','Variety doubling','multiply',2),
        ('customer_tenure','Observed tenure +30 days','add',30)]
    rows, support_rows, audit_rows = [], [], []
    mins, maxs = data[predictors].min(), data[predictors].max()
    for term, label, operation, change in specs:
        shifted = data[predictors].astype(float).copy()
        shifted[term] = shifted[term]+change if operation=='add' else shifted[term]*change
        below = shifted.lt(mins-1e-9).any(axis=1).to_numpy()
        above = shifted.gt(maxs+1e-9).any(axis=1).to_numpy()
        outside = below|above
        # All observation invoices must lie on/after first observed purchase and on/before last.
        tenure_recency = (shifted.customer_tenure < shifted.recency).to_numpy()
        # For a one-invoice customer first observed inside the 184-day window, first=last.
        one_invoice_history = (shifted.frequency.eq(1) & shifted.customer_tenure.le(184)
                               & shifted.customer_tenure.ne(shifted.recency)).to_numpy()
        window = ((shifted.recency<1)|(shifted.recency>184)|(shifted.customer_tenure>639)).to_numpy()
        logical = tenure_recency|one_invoice_history|window
        fractional = ~np.isclose(shifted.product_variety, np.round(shifted.product_variety), atol=1e-9, rtol=0)
        affected = outside|logical|fractional
        support_rows.append({'contrast':label,'n':n,
            **{f'{key}_{suffix}': (int(mask.sum()) if suffix=='n' else 100*mask.mean())
               for key, mask in [('outside_observed_range',outside),('tenure_below_recency',tenure_recency),
                 ('one_invoice_history_violation',one_invoice_history),('calendar_window_violation',window),
                 ('any_logical_violation',logical),('fractional_variety',fractional),('any_affected',affected)]
               for suffix in ['n','pct']}, 'supported_n':int((~affected).sum())})
        audit_rows.append(pd.DataFrame({'CustomerID':data.CustomerID,'contrast':label,
            'outside_observed_range':outside,'tenure_below_recency':tenure_recency,
            'one_invoice_history_violation':one_invoice_history,'calendar_window_violation':window,
            'fractional_variety':fractional,'supported':~affected}))
        sx = design(shifted)
        sp = expit(sx@beta)
        sq = sp*expit(-sx@beta)
        individual = sp-p
        individual_gradients = sq[:,None]*sx-q[:,None]*x
        for sample, mask in [('Full sample',np.ones(n,dtype=bool)),('Supported subset',~affected)]:
            if sample=='Supported subset' and not affected.any():
                continue
            assert mask.any()
            effect = individual[mask].mean()
            gradient = individual_gradients[mask].mean(axis=0)
            rows.append({'contrast':label,'predictor':term,'sample':sample,'n':int(mask.sum()),
                'baseline_mean_probability':p[mask].mean(),'shifted_mean_probability':sp[mask].mean(),
                **inference(effect,gradient)})
            gradients.append((sample,label,gradient))
    discrete = pd.DataFrame(rows)
    support = pd.DataFrame(support_rows)
    
    # Verify analytic delta-method gradients with central differences; no model fits.
    checks = []
    step = 1e-5
    for kind, label, analytic in gradients:
        if kind=='derivative':
            term_index = terms.index(label)
            def statistic(b):
                eta = x@b
                return b[term_index]*(expit(eta)*expit(-eta)).mean()
        else:
            term, _, operation, change = next(t for t in specs if t[1]==label)
            shifted = data[predictors].astype(float).copy()
            shifted[term] = shifted[term]+change if operation=='add' else shifted[term]*change
            sx = design(shifted)
            mask = np.ones(n,dtype=bool) if kind=='Full sample' else next(a for a in audit_rows if a.contrast.iloc[0]==label).supported.to_numpy()
            def statistic(b):
                return (expit(sx@b)-expit(x@b))[mask].mean()
        numeric = np.zeros(len(beta))
        for j in range(len(beta)):
            offset = np.zeros(len(beta)); offset[j]=step
            numeric[j]=(statistic(beta+offset)-statistic(beta-offset))/(2*step)
        assert np.allclose(analytic,numeric,rtol=1e-5,atol=1e-8)
        checks.append({'type':kind,'effect':label,'max_absolute_gradient_difference':np.max(np.abs(analytic-numeric))})
    
    out.mkdir()
    ames.to_csv(out/'derivative_average_marginal_effects.csv',index=False)
    discrete.to_csv(out/'average_discrete_changes.csv',index=False)
    support.to_csv(out/'contrast_support_summary.csv',index=False)
    pd.concat(audit_rows,ignore_index=True).to_csv(out/'customer_support_flags.csv',index=False)
    pd.DataFrame(v,index=terms,columns=terms).to_csv(out/'verified_coefficient_covariance.csv',index_label='term')
    pd.DataFrame({'saved_SE':coef.standard_error,'covariance_SE':np.sqrt(np.diag(v)),
        'absolute_difference':np.abs(coef.standard_error-np.sqrt(np.diag(v)))}).to_csv(out/'covariance_verification.csv',index_label='term')
    pd.DataFrame(checks).to_csv(out/'delta_gradient_verification.csv',index=False)
    pd.DataFrame({'minimum':mins,'maximum':maxs}).to_csv(out/'observed_predictor_ranges.csv',index_label='predictor')
    primary = discrete[discrete['sample'].eq('Full sample')]
    fig,ax=plt.subplots(figsize=(10,6))
    y=np.arange(len(primary))
    ax.errorbar(primary.estimate_pp,y,xerr=[primary.estimate_pp-primary.ci_lower_pp,primary.ci_upper_pp-primary.estimate_pp],fmt='o',color='#235789',capsize=4)
    ax.axvline(0,color='gray',linestyle='--',linewidth=1)
    ax.set_yticks(y,primary.contrast)
    ax.invert_yaxis()
    ax.set(xlabel='Average change in predicted probability (percentage points; pointwise 95% CI)',
        title='Original logistic model: full-sample average discrete changes')
    ax.grid(axis='x',alpha=.2)
    fig.text(.5,.055,'All 2,807 customers. Other modeled predictors held at each customer’s observed values.',ha='center',fontsize=9)
    fig.text(.5,.025,'Some shifted profiles are unsupported; see support table. Different contrast units do not rank predictor importance.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(out/'average_discrete_changes_forest.png',dpi=180)
    plt.close(fig)
    
    report=[
    'ORIGINAL LOGISTIC MODEL: AVERAGE MARGINAL EFFECTS AND AVERAGE DISCRETE CHANGES',
    'Uses saved original full-precision coefficients, the unchanged five-term specification and all 2,807 observed profiles. No refitting, interactions, model comparison or permanent exclusions. Covariance source: '+covariance_source,
    'MODEL: eta=intercept+b_R*(recency/30)+b_F*frequency+b_A*ln(AOV)+b_V*ln(variety)+b_T*(tenure/30); p=expit(eta). Natural logs, no offsets.',
    'DERIVATIVE-BASED AMEs (percentage points per unit on the existing model scale)\n'+ames.to_string(index=False),
    'AME_j = mean[b_j*p_i*(1-p_i)]. Gradient = e_j*mean[q_i] + b_j*mean[q_i*(1-2p_i)*x_i], where q_i=p_i*(1-p_i). A model-scale derivative is a local rate, not a finite one-unit shift. In particular, a derivative per ln(AOV) or ln(variety) unit is not an exact doubling effect. Frequency and variety counts use a continuous model extension for derivatives.',
    'AVERAGE DISCRETE CHANGES (percentage points)\n'+discrete.to_string(index=False),
    'ADC = mean[expit(x_shift_i beta)-expit(x_i beta)]. Every other modeled predictor remains at that customer’s observed value. +30 recency/tenure days adds 1 to the relevant scaled column; +1 invoice adds 1; +10% adds ln(1.1) to a logged column; doubling adds ln(2). All original customers contribute once to each full-sample mean.',
    'ADC gradient = mean[q_shift_i*x_shift_i - q_i*x_i]. For either estimand, SE=sqrt(g^T V g), 95% CI=estimate +/- 1.959964*SE, z=estimate/SE and two-sided p=2*Phi(-abs(z)). Effects and SEs are multiplied by 100 for percentage points. These Wald tests concern the reported function of coefficients, so derivative p-values need not numerically equal saved coefficient p-values. Difference uncertainty includes shared coefficient covariance.',
    'Covariance verified against inverse Fisher information at saved beta and saved coefficient SEs. Analytic gradients checked by central finite differences. No fitting or coefficient updates. The verified covariance is saved for subsequent analysis.',
    'Uncertainty is conditional on the observed profiles, selected subset masks and adopted specification. Intervals are pointwise, not multiplicity-adjusted; they exclude uncertainty from model selection, covariate-distribution sampling, measurement and unsupported extrapolation. They are not individual-outcome prediction intervals.',
    'SUPPORT COUNTS AND PERCENTAGES (denominator 2,807 for every percentage)\n'+support.to_string(index=False),
    'Observed predictor ranges\n'+pd.DataFrame({'min':mins,'max':maxs}).to_string(),
    'Logical checks: recency must stay in 1–184 days; tenure cannot exceed the 639 days of recorded pre-cutoff history and must be at least recency. If frequency=1 and tenure<=184, first and last qualifying purchase must be the same date, so tenure must equal recency. Distinct same-day invoices remain permitted, so no artificial upper bound on invoice count based on distinct dates is imposed. Variety counts products across invoices, not invoices, so variety need not be <=frequency.',
    'Range, logical and fractional-count flags overlap; any_affected is their union. Supported subsets retain profiles passing all these screens. Their denominators are explicit in the tables; no customer is removed from the dataset or the full-sample estimates. These subsets change the averaging population; differences from full-sample effects are not refitted coefficient differences. Passing these screens does not establish dense multivariate support or actual behavioral feasibility.',
    'PRODUCT VARIETY: The primary +10% contrast uses 1.1*V without rounding, a continuous interpolation of the fitted log-count relationship. Fractional results are not realizable product counts. The supported +10% subset additionally requires an integer result (baseline V a multiple of 10); it is a selected subgroup, not a replacement full-sample result. Doubling preserves integer counts but can exceed observed variety. No rounding or minimum-one-product substitution was applied because those would define a different contrast.',
    'OTHER RELATIONSHIPS: Holding AOV fixed while increasing frequency implies total spending changes proportionately; monetary is not a separate model control and is not held fixed. Changing AOV with frequency fixed likewise implies a spending change. More distinct products can involve different quantities/prices at the same AOV; transaction-level feasibility cannot be established from customer aggregates. Tenure and recency shifts at a fixed cutoff are hypothetical histories, not a forecast of simply waiting 30 days.',
    'INTERPRETATION: Longer recency is associated with lower probability, whereas frequency, variety and observed tenure have positive associations. AOV’s positive association remains uncertain at 5%; a confidence interval spanning zero does not prove no association. Thirty-day tenure and recency units are not calendar months. Effects are averaged over actual heterogeneous histories rather than a median customer.',
    'COMPARISON: Previous ORs were 0.8811 for +30 recency days, 1.4220 for +1 invoice, 1.0106/1.0796 for +10%/doubling AOV, 1.0255/1.2008 for +10%/doubling variety, and 1.0317 for +30 tenure days. These multiplicative odds contrasts remain unchanged. They are not probability-point changes. Earlier median-profile predictions differed because they used selected frequencies/recencies and fixed controls; the current averages weight all 2,807 observed profiles equally. Nonlinear inverse-logit mapping makes derivative effects differ from finite changes and makes probability differences vary across profiles without a statistical interaction.',
    'MARKETING: Results support using recency and repeat purchasing history to describe return propensity and monitor lapses, with breadth and observed relationship history providing additional context. They suggest hypotheses for retention outreach and cross-selling experiments, not demonstrated effects of increasing invoices or variety. Lower propensity does not imply greater response to incentives; high propensity can mean a customer returns anyway. Evaluate incremental response, offer cost and margin before targeting. Repeat propensity alone is not profitability or lifetime value.',
    'Statistical significance does not determine managerial relevance. Different contrast sizes and units prevent ranking predictor importance solely by effect magnitude. Unsupported shifts require particular caution even when CIs exclude zero. Same-sample specification selection, missing customer IDs, incomplete history, one seasonal cohort, extreme values and lack of independent validation remain limitations. These are conditional associations, not causal intervention effects or observed repeat rates.',
    ]
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==digest for path,digest in hashes.items())
    report.append('Preservation: prior model scripts/results and customer feature/outcome CSVs retain identical SHA-256 hashes.')
    (out/'marginal_effects_report.txt').write_text('\n\n'.join(report)+'\n')
    print(ames.to_string(index=False))
    print(discrete.to_string(index=False))
    print(support[['contrast','outside_observed_range_n','any_logical_violation_n','fractional_variety_n','any_affected_n','any_affected_pct','supported_n']].to_string(index=False))
    print('Maximum gradient verification difference:',max(c['max_absolute_gradient_difference'] for c in checks))


# ==================== EXECUTION AND PATHS ====================
STAGES = {'estimate': run_estimate, 'odds-ratios': run_odds_ratios, 'predicted-probabilities': run_predicted_probabilities, 'marginal-effects': run_marginal_effects}
REQUIRED = {'estimate': [('root', 'logistic_customer_features.csv'),
              ('root', 'logistic_customer_outcomes.csv'),
              ('root', 'cleaned_outputs/online_retail_II_clean.csv'),
              ('preliminary_root', 'mixed_results/mixed_coefficients.csv'),
              ('preliminary_root', 'mixed_results/model_comparison.csv'),
              ('preliminary_root', 'mixed_results/model_diagnostics.csv'),
              ('preliminary_root', 'mixed_results/functional_form_tests.csv')],
 'odds-ratios': [('final_root', 'estimation/coefficients.csv')],
 'predicted-probabilities': [('root', 'logistic_customer_features.csv'),
                             ('root', 'logistic_customer_outcomes.csv'),
                             ('final_root', 'estimation/coefficients.csv')],
 'marginal-effects': [('root', 'logistic_customer_features.csv'),
                      ('root', 'logistic_customer_outcomes.csv'),
                      ('final_root', 'estimation/coefficients.csv')]}
DESTINATIONS = {'estimate': 'estimation',
 'odds-ratios': 'odds_ratios',
 'predicted-probabilities': 'predicted_probabilities',
 'marginal-effects': 'marginal_effects'}
GROUP = 'final_model'
DEFAULT_OUTPUT = LOGISTIC / 'final_model'


def workspace_path(value, default):
    if value is None:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=[*STAGES, 'all'])
    parser.add_argument('--output-root', help='New output location, relative to workspace unless absolute')
    parser.add_argument('--final-root', help='Input final-model folder (containing estimation/, etc.)')
    parser.add_argument('--interaction-root', help='Input interaction results folder')
    parser.add_argument('--preliminary-root', help='Input preliminary folder (containing mixed_results/)')
    parser.add_argument('--check', action='store_true', help='Check prerequisite paths only; no calculations or writes')
    args = parser.parse_args(argv)
    if args.stage is None:
        parser.print_help()
        return
    output_root = workspace_path(args.output_root, DEFAULT_OUTPUT)
    final_root = workspace_path(args.final_root, LOGISTIC / 'final_model')
    interaction_root = workspace_path(args.interaction_root, LOGISTIC / 'interaction/results')
    preliminary_root = workspace_path(args.preliminary_root, LOGISTIC / 'preliminary')
    stages = list(STAGES) if args.stage == 'all' else [args.stage]
    if args.stage == 'all':
        if GROUP == 'final_model':
            final_root = output_root
        elif GROUP == 'interaction':
            interaction_root = output_root
    paths = dict(root=ROOT, final_root=final_root, interaction_root=interaction_root,
                 preliminary_root=preliminary_root, comparison_root=output_root)
    if args.check:
        missing = []
        for stage in stages:
            for key, relative in REQUIRED[stage]:
                path = paths[key] / relative
                if not path.is_file():
                    missing.append(f'{stage}: {path}')
        if missing:
            parser.error('Missing prerequisites (no automatic estimation):\n' + '\n'.join(missing))
        print('All prerequisite files exist. No analytical stage executed.')
        return
    if GROUP == 'preliminary' and args.output_root is None:
        parser.error('Preliminary review requires an explicit new --output-root.')
    if args.stage == 'all' and output_root.exists():
        parser.error(f'All-stage execution requires a new output root: {output_root}')
    # Refuse existing destinations before importing analytical libraries or fitting.
    for stage in stages:
        destination = output_root / DESTINATIONS[stage]
        if destination.exists():
            parser.error(f'Refusing to overwrite completed stage: {destination}')
    # Validate external prerequisites up front. In an all-stage run, earlier stages
    # create internal dependencies; no unrequested model is estimated to fill gaps.
    for stage in stages:
        for key, relative in REQUIRED[stage]:
            path = paths[key] / relative
            internal = args.stage == 'all' and path.is_relative_to(output_root)
            if not internal and not path.is_file():
                parser.error(f'Missing prerequisite for {stage}: {path}')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.venv/matplotlib-cache'))
    for stage in stages:
        destination = output_root / DESTINATIONS[stage]
        for key, relative in REQUIRED[stage]:
            path = paths[key] / relative
            if not path.is_file():
                parser.error(f'Missing prerequisite for {stage}: {path}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        STAGES[stage](ROOT, output_root, destination, final_root, interaction_root,
                      preliminary_root, output_root)


if __name__ == '__main__':
    main()
