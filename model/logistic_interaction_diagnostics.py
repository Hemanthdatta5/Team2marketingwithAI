"""Saved-fit diagnostics; explicitly labeled auxiliary fits only, no primary refit."""
from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import linprog
from scipy.stats import chi2
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

root=Path(__file__).resolve().parents[1]
base=root/'model/interaction_logistic_results'
out=base/'diagnostics'
if out.exists():
    raise FileExistsError(f'Refusing to overwrite {out}')
protected=[p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
protected += [root/'logistic_customer_features.csv',root/'logistic_customer_outcomes.csv',root/'cleaned_outputs/online_retail_II_clean.csv']
hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
d=pd.read_csv(root/'logistic_customer_features.csv',dtype={'CustomerID':'string'},float_precision='round_trip')
coef=pd.read_csv(base/'coefficients.csv',index_col='term',float_precision='round_trip')
v=pd.read_csv(base/'coefficient_covariance.csv',index_col='term',float_precision='round_trip').loc[coef.index,coef.index].to_numpy()
metrics=pd.read_csv(base/'model_fit.csv',float_precision='round_trip').iloc[0]
manifest=pd.read_csv(base/'estimation_sample.csv',dtype={'CustomerID':'string'})
pd.testing.assert_frame_equal(d[['CustomerID','repeat_purchase']],manifest)
x=pd.DataFrame({'const':1.,'recency_centered':(d.recency-60)/30,'frequency_centered':d.frequency-3,
 'ln_average_order_value':np.log(d.average_order_value),'ln_product_variety':np.log(d.product_variety),
 'tenure_30_days':d.customer_tenure/30})
x['recency_frequency_interaction']=x.recency_centered*x.frequency_centered
assert list(x.columns)==list(coef.index)
y=d.repeat_purchase.to_numpy(); X=x.to_numpy(); b=coef.coefficient.to_numpy(); n,k=X.shape
assert n==2807
eta=X@b; p=expit(eta); complement=expit(-eta); q=p*complement
residual=np.where(y==1,complement,-p)
ll=float(np.sum(y*eta-np.logaddexp(0,eta)))
info=X.T@(q[:,None]*X)
recovered=np.linalg.solve(info,np.eye(k))
assert np.allclose(v,recovered,rtol=1e-6,atol=1e-9)
assert np.allclose(np.sqrt(np.diag(v)),coef.standard_error,rtol=1e-8,atol=1e-10)
assert np.isclose(ll,metrics.log_likelihood,atol=1e-8,rtol=0)
z=x.astype(float).copy(); z.iloc[:,1:]=(x.iloc[:,1:]-x.iloc[:,1:].mean())/x.iloc[:,1:].std()
Z=z.to_numpy()
score=Z.T@residual
std_info=Z.T@(q[:,None]*Z)
signed=Z*(2*y-1)[:,None]
complete=linprog(np.zeros(k),A_ub=-signed,b_ub=-np.ones(n),bounds=[(None,None)]*k,method='highs')
quasi=linprog(-signed.sum(axis=0),A_ub=-signed,b_ub=np.zeros(n),bounds=[(-1,1)]*k,method='highs')
assert complete.status in [0,2] and quasi.success
stability=pd.DataFrame([{'n':n,'saved_converged':bool(metrics.converged),'saved_iterations':metrics.iterations,
 'design_rank':np.linalg.matrix_rank(X),'finite_coefficients_SE_covariance':bool(np.isfinite(b).all() and np.isfinite(v).all() and np.isfinite(coef.standard_error).all()),
 'covariance_symmetry_max_error':np.max(np.abs(v-v.T)),'covariance_min_eigenvalue':np.linalg.eigvalsh(v).min(),
 'covariance_information_max_abs_difference':np.max(np.abs(v-recovered)),
 'saved_recomputed_LL_abs_difference':abs(ll-metrics.log_likelihood),
 'max_abs_standardized_score':np.max(np.abs(score)),
 'raw_information_condition':np.linalg.cond(info),'standardized_information_condition':np.linalg.cond(std_info),
 'standardized_design_condition':np.linalg.cond(Z),'newton_correction_max_SE_units':np.max(np.abs(recovered@(X.T@residual))/coef.standard_error),
 'complete_separation':complete.success,'quasi_or_complete_separation':-quasi.fun>1e-7,
 'quasi_margin_objective':-quasi.fun,'complete_LP_status':complete.message,'quasi_LP_status':quasi.message,
 'minimum_internal_fitted_probability':p.min(),'maximum_internal_fitted_probability':p.max(),
 'internal_probabilities_above_1_minus_1e_6':int((complement<1e-6).sum())}])
vifs=pd.DataFrame({'term':x.columns[1:],'VIF':[variance_inflation_factor(X,j) for j in range(1,k)]})
# Removing only the interaction column measures design dependence, not an alternative fitted model.
vifs['VIF_without_product_column']= [variance_inflation_factor(X[:,:-1],j) for j in range(1,k-1)]+[np.nan]

h=q*np.einsum('ij,jk,ik->i',X,v,X)
pearson=residual/np.sqrt(q)
standardized=pearson/np.sqrt(1-h)
cooks=pearson**2*h/(k*(1-h)**2)
# Full minus deleted coefficient, one-step approximation; expected information for canonical logit.
delta=(X@v)*(residual/(1-h))[:,None]
dfbetas=delta/coef.standard_error.to_numpy()
j=k-1
influence=d[['CustomerID','repeat_purchase','recency','frequency','average_order_value','product_variety','customer_tenure']].copy()
influence['leverage']=h; influence['cooks_distance']=cooks
influence['pearson_residual']=pearson; influence['standardized_pearson_residual']=standardized
influence['interaction_DFBETA']=dfbetas[:,j]
influence['max_abs_DFBETA']=np.abs(dfbetas).max(axis=1)
influence['leverage_flag']=h>2*k/n; influence['cooks_flag']=cooks>4/n
influence['interaction_DFBETA_flag']=np.abs(dfbetas[:,j])>2/np.sqrt(n)
influence['standardized_residual_abs_above_3']=np.abs(standardized)>3
assert np.isfinite(influence.select_dtypes('number')).all().all() and (h<1).all()
top_interaction=influence.reindex(influence.interaction_DFBETA.abs().sort_values(ascending=False).index).head(10)
top_cook=influence.nlargest(10,'cooks_distance')
summary=pd.DataFrame([{'max_leverage':h.max(),'leverage_threshold':2*k/n,'leverage_flags':int((h>2*k/n).sum()),
 'max_cooks_distance':cooks.max(),'cooks_threshold':4/n,'cooks_flags':int((cooks>4/n).sum()),
 'max_abs_interaction_DFBETA':np.abs(dfbetas[:,j]).max(),'DFBETA_threshold':2/np.sqrt(n),
 'interaction_DFBETA_flags':int((np.abs(dfbetas[:,j])>2/np.sqrt(n)).sum()),
 'max_abs_standardized_pearson_residual':np.abs(standardized).max(),'abs_standardized_residual_above_3':int((np.abs(standardized)>3).sum())}])
rbin=pd.cut(d.recency,[0,30,60,90,120,150,184],labels=['1–30','31–60','61–90','91–120','121–150','151–184'])
fbin=pd.cut(d.frequency,[0,1,2,3,5,10,np.inf],labels=['1','2','3','4–5','6–10','11+'])
counts=pd.crosstab(rbin,fbin,dropna=False)
sparse=(d.frequency>=6)&(d.recency>90)
# Fixed targeted rule, established before supplementary fitting: top three by interaction
# DFBETA, top three by Cook, their unions, and the observed sparse high-F/long-R group.
ids_interaction=top_interaction.CustomerID.head(3).tolist()
ids_cook=top_cook.CustomerID.head(3).tolist()
checks=[(f'omit_{cid}',[cid],'Top three absolute interaction DFBETA or top three Cook distance')
        for cid in dict.fromkeys(ids_interaction+ids_cook)]
checks += [('omit_top3_interaction',ids_interaction,'Joint influence of top three interaction DFBETA cases'),
           ('omit_sparse_high_frequency_long_recency',d.loc[sparse,'CustomerID'].tolist(),'Sparse joint cell: frequency >=6 and recency >90 days (predefined from support inspection)')]

fit_records=[]
def auxiliary_fit(design,response,label):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        f=sm.GLM(response,design,family=sm.families.Binomial()).fit(maxiter=200,tol=1e-10)
    fit_records.append({'fit':label,'n':len(response),'parameters':design.shape[1],
        'rank':np.linalg.matrix_rank(design),'converged':f.converged,
        'warnings':'; '.join(str(w.message) for w in caught)})
    assert f.converged and np.isfinite(f.params).all() and np.isfinite(f.bse).all()
    return f

sens=[]; all_sens=[]
for label,ids,reason in checks:
    keep=~d.CustomerID.isin(ids)
    f=auxiliary_fit(x.loc[keep],y[keep],label)
    ci=f.conf_int(); term=x.columns[j]
    sens.append({'check':label,'justification':reason,'omitted_IDs':','.join(ids),'n':int(keep.sum()),
      'interaction_coefficient':f.params[term],'interaction_SE':f.bse[term],
      'interaction_z':f.tvalues[term],'interaction_p':f.pvalues[term],
      'ci_lower':ci.loc[term,0],'ci_upper':ci.loc[term,1],
      'coefficient_change':f.params[term]-b[j],
      'change_in_primary_SE_units':(f.params[term]-b[j])/coef.standard_error.iloc[j]})
    for term in x.columns:
        all_sens.append({'check':label,'term':term,'coefficient':f.params[term],'SE':f.bse[term],
            'p_value':f.pvalues[term],'ci_lower':ci.loc[term,0],'ci_upper':ci.loc[term,1]})
sens=pd.DataFrame(sens)

# Same restricted-cubic-spline construction used in the prior diagnostic workflow.
def nonlinear_terms(values,knots):
    a=(np.asarray(values)-knots[0])/(knots[-1]-knots[0])
    t=(knots-knots[0])/(knots[-1]-knots[0])
    return np.column_stack([np.maximum(a-u,0)**3
      -np.maximum(a-t[-2],0)**3*(t[-1]-u)/(t[-1]-t[-2])
      +np.maximum(a-t[-1],0)**3*(t[-2]-u)/(t[-1]-t[-2]) for u in t[:-2]])
flex=x.copy(); knot_rows=[]; bases={}
raw_names=['recency','frequency','average_order_value','product_variety','customer_tenure']
for term,raw in zip(x.columns[1:6],raw_names):
    knots=np.array([1.,2.,4.,8.]) if raw=='frequency' else np.quantile(d[raw],[.05,.35,.65,.95])
    raw_knots=knots.copy()
    if raw=='recency': knots=(knots-60)/30
    elif raw=='frequency': knots=knots-3
    elif raw=='customer_tenure': knots=knots/30
    else: knots=np.log(knots)
    bases[term]=nonlinear_terms(x[term],knots)
    for m in range(2): flex[f'{term}_nonlinear{m+1}']=bases[term][:,m]
    knot_rows.append({'term':term,**{f'raw_knot_{m+1}':value for m,value in enumerate(raw_knots)}})
f_full=auxiliary_fit(flex,y,'all_five_main_effect_curvature')
functional=[{'test':'All five main-effect curvatures','df':10,'LR':2*(f_full.llf-ll),
    'p_value':chi2.sf(max(0,2*(f_full.llf-ll)),10)}]
for term in x.columns[1:6]:
    reduced=flex.drop(columns=[f'{term}_nonlinear1',f'{term}_nonlinear2'])
    fr=auxiliary_fit(reduced,y,f'curvature_reduced_{term}')
    lr=2*(f_full.llf-fr.llf)
    functional.append({'test':term,'df':2,'LR':lr,'p_value':chi2.sf(max(0,lr),2)})
functional=pd.DataFrame(functional)
functional['Holm_p_five_main_effect_tests']=np.nan
functional.loc[1:5,'Holm_p_five_main_effect_tests']=multipletests(functional.loc[1:5,'p_value'],method='holm')[1]
# Limited targeted check of bilinear moderation beyond flexible additive terms.
mod=flex.copy()
for m in range(2):
    mod[f'nonlinear_R_by_F_{m}']=bases['recency_centered'][:,m]*x.frequency_centered
    mod[f'nonlinear_F_by_R_{m}']=bases['frequency_centered'][:,m]*x.recency_centered
fm=auxiliary_fit(mod,y,'nonlinear_moderation_diagnostic')
df=np.linalg.matrix_rank(mod)-np.linalg.matrix_rank(flex)
moderation=pd.DataFrame([{'test':'Four nonlinear moderation terms beyond flexible main effects',
 'df':df,'LR':2*(fm.llf-f_full.llf),'p_value':chi2.sf(max(0,2*(fm.llf-f_full.llf)),df)}])

out.mkdir()
for table,name in [(stability,'numerical_stability'),(vifs,'vif'),(influence,'influence_all_customers'),
 (summary,'influence_summary'),(top_interaction,'top_interaction_influence'),(top_cook,'top_cooks_distance'),
 (sens,'targeted_sensitivity'),(pd.DataFrame(all_sens),'sensitivity_all_coefficients'),
 (functional,'functional_form_tests'),(moderation,'nonlinear_moderation_test'),
 (pd.DataFrame(fit_records),'auxiliary_fit_status'),(pd.DataFrame(knot_rows),'spline_knots')]:
    table.to_csv(out/f'{name}.csv',index=False)
pd.DataFrame(dfbetas,index=d.CustomerID,columns=x.columns).to_csv(out/'dfbetas.csv')
counts.to_csv(out/'joint_recency_frequency_counts.csv')
influence.loc[sparse].to_csv(out/'sparse_high_frequency_long_recency_customers.csv',index=False)

fig,axes=plt.subplots(1,2,figsize=(12,5))
axes[0].scatter(d.recency,d.frequency,alpha=.35,s=13,color='#235789')
axes[0].scatter(d.loc[sparse,'recency'],d.loc[sparse,'frequency'],facecolors='none',edgecolors='#c44e52',s=80,label='Frequency ≥6, recency >90')
for row in influence.loc[sparse].itertuples(): axes[0].annotate(row.CustomerID,(row.recency,row.frequency),fontsize=8,xytext={'14227':(-35,-20),'17504':(8,12),'18008':(18,-18)}[row.CustomerID],textcoords='offset points',arrowprops={'arrowstyle':'-','lw':.6})
axes[0].set(yscale='log',xlabel='Recency (days)',ylabel='Qualifying invoices (log scale)',title='Observed joint purchasing characteristics')
axes[0].legend(fontsize=8)
im=axes[1].imshow(counts.to_numpy(),norm=LogNorm(vmin=1,vmax=counts.to_numpy().max()),cmap='Blues',aspect='auto')
axes[1].set_xticks(range(len(counts.columns)),counts.columns)
axes[1].set_yticks(range(len(counts.index)),counts.index)
axes[1].set(xlabel='Frequency',ylabel='Recency (days)',title='Customer counts; zeros are empty cells')
for a in range(counts.shape[0]):
    for c in range(counts.shape[1]):
        val=counts.iloc[a,c]; axes[1].text(c,a,str(val),ha='center',va='center',color='white' if val>80 else 'black')
fig.colorbar(im,ax=axes[1],label='Count (log color scale)')
fig.tight_layout();fig.savefig(out/'joint_support.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(14,4.5))
axes[0].scatter(h,standardized,s=12,alpha=.4)
axes[0].axvline(2*k/n,color='orange',ls='--');axes[0].set(xlabel='Leverage',ylabel='Standardized Pearson residual')
axes[1].scatter(np.arange(n),cooks,s=12,alpha=.4);axes[1].axhline(4/n,color='orange',ls='--');axes[1].set(xlabel='Customer row (not time)',ylabel="Cook's distance")
axes[2].scatter(np.arange(n),dfbetas[:,j],s=12,alpha=.4)
for value in [-2/np.sqrt(n),2/np.sqrt(n)]: axes[2].axhline(value,color='orange',ls='--')
for idx in top_interaction.index[:3]: axes[2].annotate(d.CustomerID.iloc[idx],(idx,dfbetas[idx,j]),fontsize=8)
axes[2].set(xlabel='Customer row (not time)',ylabel='Interaction DFBETA (full minus deletion)')
fig.suptitle('Saved interaction fit: influence diagnostics; lines are review flags')
fig.tight_layout();fig.savefig(out/'influence_diagnostics.png',dpi=180);plt.close(fig)

report=[
'RECENCY × FREQUENCY INTERACTION — DIAGNOSTICS',
'Primary estimates are loaded unchanged. All 2,807 CustomerID/outcome pairs match the saved interaction manifest. No primary or original model refit. Internal fitted means are used solely for residual, information and influence calculations; no scenario prediction analysis or conditional odds ratios.',
'NUMERICAL STABILITY\n'+stability.to_string(index=False),
'Saved convergence is verified by finite coefficients/SEs, covariance symmetry and positive definiteness, agreement with inverse information, saved/recomputed likelihood and small score/Newton correction at saved beta. Condition numbers are reported after scaling as well as raw; differing units inflate raw conditioning. Complete separation LP seeks all signed margins >=1; quasi-separation LP seeks nonnegative margins with positive total, bounding coefficients to fix scale. Numerical threshold for positive total is 1e-7; optimizer success alone is not the separation test.',
'MULTICOLLINEARITY\n'+vifs.to_string(index=False),
'VIFs regress each design column on all other columns with an intercept. The no-product-column VIFs are design-only calculations, not fitted alternative outcome models. An interaction can be correlated with its parent terms despite centering, especially with skewness and uneven support. Main effects refer to F=3 and R=60; their conditional meanings and precision must be considered alongside VIFs, not a universal cutoff.',
'JOINT SUPPORT\n'+counts.to_string(),
'Frequency >=6 and recency >90 has only three customers: 14227 (6,97), 17504 (7,107), 18008 (6,104). No frequency >=4 occurs beyond 120 days, and none with frequency >=11 beyond 60 days. There are 88 customers with >=11 invoices, 84 at recency <=30. This wedge-shaped distribution limits independent information on the interaction and makes high-frequency/long-inactivity interpretation heavily dependent on extrapolation. Global ranges alone do not establish joint support. Counts use descriptive bins, not model terms.',
'INFLUENCE SUMMARY\n'+summary.to_string(index=False),
'TOP ABSOLUTE INTERACTION DFBETAs\n'+top_interaction.to_string(index=False),
'TOP COOK DISTANCES\n'+top_cook.to_string(index=False),
'Leverage h_i=q_i*x_i^T V x_i. Standardized residuals are Pearson residuals divided by sqrt(1-h_i). Cook distance=Pearson_i^2*h_i/[k*(1-h_i)^2]. DFBETA_j approximates (beta_full-beta_deleted)_j/SE_full_j using V*x_i*(y_i-p_i)/(1-h_i). Expected information is appropriate for canonical Bernoulli logit; stable inverse-logit complements avoid zero residual artifacts near p=1. These are one-step deletion approximations, not exact case-removal fits. Thresholds 2k/n, 4/n, 2/sqrt(n) are review flags, not deletion criteria.',
'TARGETED SUPPLEMENTARY SENSITIVITY\n'+sens.to_string(index=False),
'Before fitting sensitivity models, selection was fixed to single omissions of the top three absolute interaction DFBETA and top three Cook cases (deduplicated), joint omission of the top three interaction cases, and joint omission of the three customers in the sparse >=6-invoice/>90-day group. These checks assess individual and tail support dependence. No threshold flags alone caused permanent deletion; no omission was sought to obtain significance. All primary estimates retain 2,807 customers. Auxiliary coefficient tables, denominators, IDs and convergence statuses are saved. Sample-dependent p-value crossings are exploratory sensitivity evidence, not preferred specifications.',
'FUNCTIONAL FORM\n'+functional.to_string(index=False),
'All five main effects receive two restricted cubic spline nonlinear terms each while retaining the agreed product term. Four knots use 5th/35th/65th/95th percentiles except frequency uses 1,2,4,8 to avoid repeated quantiles, consistent with prior diagnostics. The omnibus diagnostic compares this nested flexible extension with the saved primary likelihood (10 df). Each two-df predictor test removes only its curvature from the flexible fit, leaving the other controls flexible. Holm adjustment covers these five tests, not the entire exploratory diagnostic sequence.',
'LIMITED BILINEARITY CHECK\n'+moderation.to_string(index=False),
'The additional four terms are recency nonlinear spline bases times centered frequency, and frequency nonlinear bases times centered recency, retaining the flexible additive bases and original interaction. This is a targeted nonlinear-moderation diagnostic, not alternative-interaction selection. It is not a full arbitrary two-dimensional surface. Sparse support limits power and interpretability. Nested likelihood tests here assess functional form, not formal selection between the original and interaction models; no AIC/BIC ranking or preferred model is produced.',
'AUXILIARY FIT STATUS\n'+pd.DataFrame(fit_records).to_string(index=False),
'LIMITATIONS: Nonrejection does not establish correct functional form. Curvature, omitted variables and sparse tails can affect interaction estimates. Results remain conditional, noncausal associations in a selected seasonal cohort, with incomplete histories and prior same-sample specification exploration. Convergence and low VIF alone cannot establish stable interaction inference.',
]
report.append('DIAGNOSTIC SUMMARY AND READINESS\nThe primary fit is numerically stable: convergence, score, covariance and separation checks are satisfactory. Seven fitted means lie extremely near one; these are internal diagnostics, not evidence of separation or validated tail predictions. The large raw condition number is partly scaling; standardized information conditioning is much less extreme.\n\nIntroducing the product column materially increases linear dependence for frequency and the product term, and moderately for recency. This does not invalidate the model or justify removing required main effects, but contributes to uncertainty about separate conditional slopes. Centering improves reference interpretation; it does not remove dependence created by the skewed joint distribution.\n\nThe largest interaction-influence case is customer 17504: seven invoices, recency 107 days, no observed repeat. This customer is one of only three high-frequency/long-recency customers. Customers 18073 and 16180 are frequent, recently active non-repeaters. Their influence is substantively understandable rather than evidence of invalid transactions. All targeted omission estimates remain negative and all 95% intervals include zero. Direction and the conventional 5% conclusion are stable in these checks; magnitude and p-values move enough to retain an uncertainty caveat. These few checks do not establish global robustness.\n\nFunctional-form adequacy is a material unresolved concern: the omnibus main-effect curvature diagnostic rejects at 5%, although no individual predictor does after the five-test Holm adjustment. The targeted nonlinear-moderation diagnostic also rejects. This suggests the simple bilinear interaction may leave structure unmodeled; it does not isolate the correct replacement, establish causal moderation, or prove the evidence is independent of sparse-tail observations. The moderation test is exploratory and not adjusted across the broader diagnostic sequence. All auxiliary fits converged without fitting warnings and had full-rank designs.\n\nThe saved model is computationally usable for cautious further interpretation, but it should not be described as having passed functional-form adequacy or as providing robust evidence of a recency-frequency interaction. Sparse high-frequency/long-inactivity support, collinearity and curvature deserve explicit qualifications. No preferred model is selected. The primary 2,807-customer model remains unchanged.\n\nIMPLEMENTATION NOTE: A pandas dtype FutureWarning occurred during standardized-design construction, not during estimation. Casting the diagnostic copy explicitly to float resolves it for future execution without changing the calculations or saved results.')
assert all(hashlib.sha256(pth.read_bytes()).hexdigest()==hsh for pth,hsh in hashes.items())
report.append('Preservation verified: all prior model files, saved estimates and datasets retain identical SHA-256 hashes. No permanent exclusions or primary specification changes.')
(out/'diagnostic_report.txt').write_text('\n\n'.join(report)+'\n')
print(stability.to_string(index=False)); print(vifs.to_string(index=False)); print(summary.to_string(index=False))
print(sens.to_string(index=False));print(functional.to_string(index=False));print(moderation.to_string(index=False))
print('TOP INTERACTION CASES\n'+top_interaction.head(3).to_string(index=False))
