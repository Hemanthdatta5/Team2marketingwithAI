"""Requested conditional profiles from saved coefficients; no fitting or AMEs.
Run from the workspace root with its .venv and MPLCONFIGDIR configured.
"""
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

root = Path(__file__).resolve().parents[1]
out = root / 'model/original_logistic_predicted_probabilities'
if out.exists():
    raise FileExistsError(f'Refusing to overwrite {out}')
prior = [p for p in (root / 'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
prior += [root / 'logistic_customer_features.csv', root / 'logistic_customer_outcomes.csv']
hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in prior}
data = pd.read_csv(root / 'logistic_customer_features.csv', dtype={'CustomerID': 'string'}, float_precision='round_trip')
coef = pd.read_csv(root / 'model/original_logistic_results/coefficients.csv', index_col='term', float_precision='round_trip')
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
