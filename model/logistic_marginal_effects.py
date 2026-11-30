"""Average derivatives and finite contrasts from saved original fit; never refits."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / 'model/original_logistic_marginal_effects'
if out.exists():
    raise FileExistsError(f'Refusing to overwrite {out}')
protected = [p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
protected += [root/'logistic_customer_features.csv', root/'logistic_customer_outcomes.csv']
hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
data = pd.read_csv(root/'logistic_customer_features.csv', dtype={'CustomerID':'string'}, float_precision='round_trip')
coef = pd.read_csv(root/'model/original_logistic_results/coefficients.csv', index_col='term', float_precision='round_trip')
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
cov_path = root/'model/original_logistic_predicted_probabilities/recovered_coefficient_covariance.csv'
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
