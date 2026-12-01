"""Estimate only the agreed centered recency-frequency interaction model.
Run: .venv/bin/python -B model/logistic_interaction.py
"""
from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

root = Path(__file__).resolve().parents[1]
out = root/'model/interaction_logistic_results'
if out.exists():
    raise FileExistsError(f'Refusing to overwrite completed results: {out}')
source = root/'logistic_customer_features.csv'
protected = [source, root/'logistic_customer_outcomes.csv', root/'cleaned_outputs/online_retail_II_clean.csv']
protected += [p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
data = pd.read_csv(source, dtype={'CustomerID':'string'}, float_precision='round_trip')
cols = ['CustomerID','repeat_purchase']
outcomes = pd.read_csv(root/'logistic_customer_outcomes.csv', dtype={'CustomerID':'string'})
# The adopted original fit used every feature-file row, and matched the saved mixed fit.
# Its predecessor's customer-level artifact supplies a historical ID/outcome manifest.
prior = pd.read_csv(root/'model/mixed_logistic_results/mixed_influence_all_customers.csv',
                    dtype={'CustomerID':'string'}, usecols=cols)
verification = []
for label, frame in [('features',data),('outcomes',outcomes),('saved adopted mixed sample',prior)]:
    assert len(frame)==2807 and not frame.CustomerID.duplicated().any()
    assert frame[cols].notna().all().all() and frame.repeat_purchase.isin([0,1]).all()
    pd.testing.assert_frame_equal(data[cols].sort_values('CustomerID').reset_index(drop=True),
                                  frame[cols].sort_values('CustomerID').reset_index(drop=True))
    verification.append({'source':label,'n':len(frame),'repeat':int(frame.repeat_purchase.sum()),
                         'nonrepeat':int((1-frame.repeat_purchase).sum()),'exact_ID_outcome_match':True})
assert data.repeat_purchase.sum()==1693
predictors = ['recency','frequency','average_order_value','product_variety','customer_tenure']
assert data[predictors].notna().all().all() and np.isfinite(data[predictors].to_numpy()).all()
assert data[['average_order_value','product_variety']].gt(0).all().all()
x = pd.DataFrame({'const':1., 'recency_centered':(data.recency-60)/30,
    'frequency_centered':data.frequency-3,
    'ln_average_order_value':np.log(data.average_order_value),
    'ln_product_variety':np.log(data.product_variety),
    'tenure_30_days':data.customer_tenure/30})
x['recency_frequency_interaction'] = x.recency_centered*x.frequency_centered
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    fit = sm.GLM(data.repeat_purchase.astype(int),x,family=sm.families.Binomial()).fit(maxiter=200,tol=1e-10)
ci = fit.conf_int()
coef = pd.DataFrame({'coefficient':fit.params,'standard_error':fit.bse,'z':fit.tvalues,
                     'p_value':fit.pvalues,'ci_lower':ci[0],'ci_upper':ci[1]})
n,k=x.shape
n1=int(data.repeat_purchase.sum()); n0=n-n1
null_ll=n1*np.log(n1/n)+n0*np.log(n0/n)
metrics=pd.DataFrame([{'n':n,'parameters_including_intercept':k,'repeat_purchase_1':n1,
    'repeat_purchase_0':n0,'converged':fit.converged,'iterations':fit.fit_history['iteration'],
    'log_likelihood':fit.llf,'McFadden_R2':1-fit.llf/null_ll,
    'AIC':-2*fit.llf+2*k,'BIC':-2*fit.llf+np.log(n)*k,'null_log_likelihood':null_ll,
    'warnings':'; '.join(str(w.message) for w in caught)}])
assert fit.converged and np.isfinite(coef.to_numpy()).all()
cov=fit.cov_params()
assert np.allclose(np.sqrt(np.diag(cov)),fit.bse)
assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
out.mkdir()
coef.to_csv(out/'coefficients.csv',index_label='term')
cov.to_csv(out/'coefficient_covariance.csv',index_label='term')
metrics.to_csv(out/'model_fit.csv',index=False)
pd.DataFrame(verification).to_csv(out/'sample_verification.csv',index=False)
data[cols].to_csv(out/'estimation_sample.csv',index=False)
pd.DataFrame([{'path':str(p.relative_to(root)),'sha256':h} for p,h in hashes.items()]).to_csv(out/'preserved_file_checksums.csv',index=False)
spec = ('Y_i | X_i ~ Bernoulli(p_i); log[p_i/(1-p_i)] = beta_0 + beta_R*((R_i-60)/30) '
        '+ beta_F*(F_i-3) + beta_A*ln(A_i) + beta_V*ln(V_i) + beta_T*(T_i/30) '
        '+ beta_RF*((R_i-60)/30)*(F_i-3).')
report=[
'INITIAL RECENCY-FREQUENCY INTERACTION LOGISTIC ESTIMATION',spec,
'R=recency in calendar days; F=distinct qualifying observation invoices; A=average order value; V=merchandise product variety; T=observed tenure in calendar days. Natural logs, no offsets.',
'Observation March 1–August 31, 2011; outcome September 1–November 29, 2011. repeat_purchase=1 denotes at least one qualifying outcome purchase; 0 denotes none observed within that 90-day period.',
'Unpenalized Bernoulli maximum likelihood, logit link, statsmodels GLM IRLS (maxiter=200, tol=1e-10). Model-based standard errors, asymptotic normal z-tests and pointwise 95% Wald intervals. No random split or exclusions.',
'All five original main effects retained. Centering recency/frequency is a reparameterization of their main effects; only their product is an added model term.',
coef.to_string(),metrics.to_string(index=False),
'SAMPLE VERIFICATION\n'+pd.DataFrame(verification).to_string(index=False),
'The original script used all feature-file customers without filtering. The original results matched the saved mixed specification. Exact CustomerID/outcome equality was verified against both the outcome file and the historical mixed-fit customer manifest, not merely counts. A manifest for this interaction fit is saved.',
'MAIN-EFFECT REFERENCES: beta_R is the recency association per 30 days at F=3. beta_F is the per-invoice frequency association at R=60 days. beta_RF is the change in the recency log-odds slope per additional invoice (equivalently the change in the frequency log-odds slope per additional 30 recency days). This is a logit-scale interaction; it is not itself a probability-point interaction effect.',
'Intercept is at R=60, F=3, A=1, V=1, T=0; that full reference profile is not substantively representative. AOV, variety and tenure coefficients remain conditional on all other modeled terms.',
'Initial estimation only: no original-model refit, alternative interactions, detailed diagnostics, conditional odds ratios, probability analysis or formal model comparison. Likelihood optimization internally evaluates the inverse-logit link as part of estimation.',
'Prior analytical files and all three input datasets retain identical SHA-256 checksums. Inference remains observational and conditional, with the prior same-sample selection, seasonal cohort, missing-ID selection and incomplete-history limitations. Convergence alone does not establish adequacy; detailed assessment and model comparison remain pending.',
f'Software: numpy {np.__version__}, pandas {pd.__version__}, statsmodels {sm.__version__}.'
]
(out/'interaction_model_report.txt').write_text('\n\n'.join(report)+'\n')
print(coef.to_string())
print(metrics.to_string(index=False))
print(pd.DataFrame(verification).to_string(index=False))
