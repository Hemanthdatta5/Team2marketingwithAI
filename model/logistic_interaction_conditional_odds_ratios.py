"""Conditional log-odds slopes from saved interaction estimates; no fitting."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm

root=Path(__file__).resolve().parents[1]
base=root/'model/interaction_logistic_results'
out=base/'conditional_odds_ratios'
if out.exists():
    raise FileExistsError(f'Refusing to overwrite {out}')
protected=[p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
b=pd.read_csv(base/'coefficients.csv',index_col='term',float_precision='round_trip')
v=pd.read_csv(base/'coefficient_covariance.csv',index_col='term',float_precision='round_trip').loc[b.index,b.index]
original=pd.read_csv(root/'model/original_logistic_results/coefficients.csv',index_col='term',float_precision='round_trip')
assert np.allclose(np.sqrt(np.diag(v)),b.standard_error)
assert np.allclose(v,v.T)
zcrit=norm.ppf(.975)
rows=[]; weights=[]
for term,condition,levels,original_term in [
    ('recency_centered','frequency',[1,3,6],'recency'),
    ('frequency_centered','recency_days',[30,60,90],'frequency')]:
    for level in levels:
        multiplier=level-3 if condition=='frequency' else (level-60)/30
        c=pd.Series(0.,index=b.index)
        c[term]=1.;c['recency_frequency_interaction']=multiplier
        slope=float(c@b.coefficient)
        se=np.sqrt(float(c@v@c))
        lower,upper=slope-zcrit*se,slope+zcrit*se
        ratio=np.exp(slope)
        old=original.loc[original_term]
        rows.append({'association':'Recency +30 days' if condition=='frequency' else 'Frequency +1 invoice',
            'conditioning_variable':condition,'conditioning_value':level,'interaction_multiplier':multiplier,
            'conditional_coefficient':slope,'standard_error':se,'z':slope/se,
            'p_value':2*norm.sf(abs(slope/se)),'coefficient_ci_lower':lower,'coefficient_ci_upper':upper,
            'odds_ratio':ratio,'OR_ci_lower':np.exp(lower),'OR_ci_upper':np.exp(upper),
            'odds_change_percent':100*(ratio-1),'odds_change_ci_lower_percent':100*(np.exp(lower)-1),
            'odds_change_ci_upper_percent':100*(np.exp(upper)-1),
            'original_model_OR':np.exp(old.coefficient),
            'original_model_OR_ci_lower':np.exp(old.ci_lower),'original_model_OR_ci_upper':np.exp(old.ci_upper)})
        weights.append({'association':rows[-1]['association'],'conditioning_value':level,**c.to_dict()})
results=pd.DataFrame(rows)
assert np.isfinite(results.select_dtypes('number')).all().all()
# At the centering levels, the conditional calculation must reproduce the main effect.
for term,condition,value in [('recency_centered','frequency',3),('frequency_centered','recency_days',60)]:
    row=results[(results.conditioning_variable==condition)&results.conditioning_value.eq(value)].iloc[0]
    assert np.isclose(row.conditional_coefficient,b.loc[term,'coefficient'])
    assert np.isclose(row.standard_error,b.loc[term,'standard_error'])
interaction=b.loc['recency_frequency_interaction']
out.mkdir()
results.to_csv(out/'conditional_odds_ratios.csv',index=False)
pd.DataFrame(weights).to_csv(out/'linear_contrast_weights.csv',index=False)
interaction.to_frame().T.to_csv(out/'saved_interaction_coefficient.csv',index_label='term')
report=[
'INTERACTION MODEL: CONDITIONAL LOG-ODDS COEFFICIENTS AND ODDS RATIOS',
'Uses the saved original interaction coefficients and full covariance matrix. Neither model was refitted. All six comparisons refer to the unchanged 2,807-customer model and hold the other modeled predictors constant. No predicted probabilities are calculated.',
'INTERACTION COEFFICIENT\n'+interaction.to_string(),
'With R_c=(R-60)/30 and F_c=F-3, eta=beta_0+beta_R*R_c+beta_F*F_c+beta_A*ln(AOV)+beta_V*ln(variety)+beta_T*(tenure/30)+beta_RF*R_c*F_c.',
'Centering makes beta_R the log-odds association of an additional 30 recency days at three invoices, and beta_F the log-odds association of an additional invoice at recency 60 days. It does not change fitted values or create/remove interaction evidence. These are conditional references, not averaged effects. The intercept also sets AOV=1, variety=1 and tenure=0; it is not a typical customer baseline.',
f'The interaction estimate is {interaction.coefficient:.6f}, SE {interaction.standard_error:.6f}, z={interaction.z:.6f}, p={interaction.p_value:.6f}, with 95% CI [{interaction.ci_lower:.6f}, {interaction.ci_upper:.6f}]. Each extra invoice shifts the per-30-day recency log-odds slope by this amount. Equivalently, each extra 30 recency days shifts the per-invoice log-odds slope by the same amount. Its negative direction suggests stronger negative inactivity association at higher frequency within this specification, but the interval includes zero and a small positive value. This is not conclusive evidence that frequent customers are more sensitive to inactivity, nor proof that associations are identical.',
'FORMULAS: Recency coefficient at F=f: beta_R+(f-3)*beta_RF. Frequency coefficient at R=r: beta_F+((r-60)/30)*beta_RF. For either coefficient L=c^T beta, Var(L)=c^T V c; specifically Var(beta_main)+a^2 Var(beta_RF)+2a Cov(beta_main,beta_RF). The covariance term is retained. SE=sqrt(Var(L)); z=L/SE; p=2*Phi(-abs(z)); log-odds CI=L +/- 1.959964*SE. OR=exp(L), OR CI=exp(log-odds CI), percentage change in odds=100*(OR-1). Intervals are pointwise Wald intervals, not simultaneous or adjusted for previous specification exploration.',
'CONDITIONAL RESULTS\n'+results.to_string(index=False),
'CONDITIONAL RECENCY PATTERN: Estimated odds reductions become larger as frequency increases from one to three to six invoices. All three conditional recency associations exclude zero at 5%, although the six-invoice estimate has a wider interval. Significance of each conditional slope does not establish a significant difference between slopes. Differences in slopes here are nonzero multiples of the same interaction coefficient, whose p-value is 0.1126. No separate cross-profile hypothesis tests were conducted.',
'CONDITIONAL FREQUENCY PATTERN: Estimated per-invoice odds increases become smaller as recency increases from 30 to 60 to 90 days. Each conditional frequency association excludes zero log-odds change, but this does not establish that the associations differ across recency levels. Evidence for that variation rests on the uncertain interaction coefficient.',
'DESCRIPTIVE ORIGINAL-MODEL COMPARISON: The original model imposed a common OR of 0.881130 for 30 additional recency days (95% CI 0.834844–0.929983), and 1.422011 for one extra invoice (95% CI 1.314901–1.537847), independent of the other predictor. The interaction model allows these conditional ORs to vary. Differences between reported estimates are descriptive, not tests of model superiority, coefficient differences or preferred specification. Centered main effects should not be confused with population-average effects.',
'DIAGNOSTIC LIMITATIONS: The saved fit is numerically stable without detected complete/quasi separation, but VIFs are 11.85 for frequency and 9.92 for the interaction (recency 3.31), reflecting substantial dependence between terms. Full covariance propagation handles estimation uncertainty under the model, not misspecification or weak support.',
'High-frequency/long-inactivity support is sparse: only three customers have frequency >=6 and recency >90; none have frequency >=4 beyond 120 days, and none have >=11 invoices beyond 60 days. Six-invoice recencies range from 1 to 104 days. The recency OR at six invoices is assumed constant across recency by the bilinear form, but this should not be read as well-supported evidence for a six-invoice customer moving from 120 to 150 days. Likewise, the frequency OR at 90 days is not empirical evidence for arbitrary changes among high-frequency profiles. These tables describe model slopes, not a newly verified set of individual feasible transitions.',
'Targeted omission checks retained a negative interaction but moved its estimate approximately from -0.0367 to -0.0539 and p-values from 0.068 to 0.214; all intervals included zero. Customer 17504, with seven invoices, recency 107 and no repeat purchase, was especially relevant to sparse-tail influence. Other influential cases were recently active frequent non-repeaters. These checks do not justify deleting customers or establish exhaustive robustness.',
'Functional form remains unresolved: joint main-effect curvature p=0.0412, and exploratory nonlinear-moderation diagnostic p=0.00841. No individual main-effect curvature test rejected after the five-test Holm correction. The conditional OR pattern is imposed by the agreed bilinear interaction and may oversimplify the relationship. Its Wald intervals do not include uncertainty from these concerns or prior model selection.',
'MARKETING: Historical frequency and recency jointly describe retention propensity. The results can motivate monitoring lapses among previously frequent buyers and testing differentiated outreach. They do not establish that frequent customers suffer a larger causal penalty from inactivity, that increasing invoice counts causes retention, or that a segment will respond incrementally to an offer. Targeting also requires costs, margins and experimental response evidence. Statistical significance is not managerial importance.',
'ODDS ARE NOT PROBABILITIES: A percentage decrease/increase in odds is neither a percentage-point change nor the same relative change in probability. Probability implications depend on baseline risk and the other characteristics; none are calculated here. Results concern observed conditional associations within one selected seasonal customer cohort, not causal effects or validated future performance.',
]
assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
report.append('All previous model files and results retained identical SHA-256 hashes. No formal model comparison, alternative estimation or preferred-model selection performed.')
(out/'conditional_odds_ratio_report.txt').write_text('\n\n'.join(report)+'\n')
print(results[['association','conditioning_value','conditional_coefficient','standard_error','odds_ratio','OR_ci_lower','OR_ci_upper','p_value','odds_change_percent']].to_string(index=False))
