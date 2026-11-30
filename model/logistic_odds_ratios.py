"""Report odds ratios from the saved original fit; never refits models.
Run: .venv/bin/python model/logistic_odds_ratios.py
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
source = root / 'model/original_logistic_results/coefficients.csv'
output = root / 'model/original_logistic_odds_ratios'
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
