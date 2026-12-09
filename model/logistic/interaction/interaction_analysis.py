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
    """Preserved analytical stage from logistic_interaction.py."""
    from pathlib import Path
    import hashlib
    import warnings
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    
    
    out = stage_output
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
    prior = pd.read_csv(preliminary_root / 'mixed_results/mixed_influence_all_customers.csv',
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


# ==================== DIAGNOSTICS ====================
def run_diagnostics(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_interaction_diagnostics.py."""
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
    
    
    base=interaction_root
    out = stage_output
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


# ==================== CONDITIONAL-ODDS-RATIOS ====================
def run_conditional_odds_ratios(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_interaction_conditional_odds_ratios.py."""
    from pathlib import Path
    import hashlib
    import numpy as np
    import pandas as pd
    from scipy.stats import norm
    
    
    base=interaction_root
    out = stage_output
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    protected=[p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    b=pd.read_csv(base/'coefficients.csv',index_col='term',float_precision='round_trip')
    v=pd.read_csv(base/'coefficient_covariance.csv',index_col='term',float_precision='round_trip').loc[b.index,b.index]
    original=pd.read_csv(final_root / 'estimation/coefficients.csv',index_col='term',float_precision='round_trip')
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


# ==================== PREDICTED-PROBABILITIES ====================
def run_predicted_probabilities(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_interaction_predicted_probabilities.py."""
    from pathlib import Path
    import hashlib
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from scipy.stats import norm
    
    
    base=interaction_root
    out = stage_output
    old=final_root / 'predicted_probabilities'
    protected=[p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    prior=pd.read_csv(old/'predicted_probabilities.csv',float_precision='round_trip')
    controls=pd.read_csv(old/'fixed_controls.csv',index_col='variable',float_precision='round_trip')
    support=pd.read_csv(old/'profile_support.csv',float_precision='round_trip')
    cols=['recency','frequency','average_order_value','product_variety','customer_tenure']
    profiles=prior[cols].copy()
    assert len(profiles)==15 and not profiles[['recency','frequency']].duplicated().any()
    assert set(zip(profiles.recency,profiles.frequency))=={(r,f) for r in [30,60,90,120,150] for f in [1,3,6]}
    for c in cols[2:]:
        assert (profiles[c]==controls.loc[c,'median']).all()
    pd.testing.assert_frame_equal(profiles,prior[cols],check_exact=True)
    pd.testing.assert_frame_equal(prior[['frequency','recency','support_flag']],support[['frequency','recency','support_flag']],check_exact=True)
    b=pd.read_csv(base/'coefficients.csv',index_col='term',float_precision='round_trip')
    v=pd.read_csv(base/'coefficient_covariance.csv',index_col='term',float_precision='round_trip').loc[b.index,b.index]
    assert np.allclose(np.sqrt(np.diag(v)),b.standard_error)
    x=pd.DataFrame({'const':1.,'recency_centered':(profiles.recency-60)/30,
        'frequency_centered':profiles.frequency-3,'ln_average_order_value':np.log(profiles.average_order_value),
        'ln_product_variety':np.log(profiles.product_variety),'tenure_30_days':profiles.customer_tenure/30})
    x['recency_frequency_interaction']=x.recency_centered*x.frequency_centered
    x=x[list(b.index)]
    eta=x.to_numpy()@b.coefficient.to_numpy()
    se=np.sqrt(np.einsum('ij,jk,ik->i',x,v,x))
    z=norm.ppf(.975)
    results=profiles.copy()
    results['linear_predictor']=eta
    results['linear_predictor_SE']=se
    results['probability']=expit(eta)
    results['ci_lower']=expit(eta-z*se)
    results['ci_upper']=expit(eta+z*se)
    results['support_flag']=prior.support_flag
    results['support_classification']=prior.support_flag.map({'Broader local support':'Better-supported',
        'Sparse joint neighborhood':'Sparse','Outside frequency-specific recency range':'Extrapolated'})
    mask=results.frequency.isin([1,3])&results.recency.isin([30,60,90])
    better=results.loc[mask].copy()
    assert len(better)==6 and better.support_classification.eq('Better-supported').all()
    assert ((results.ci_lower<results.probability)&(results.probability<results.ci_upper)).all()
    # Independent row-wise calculation verifies coefficient order and quadratic variances.
    for i,row in x.iterrows():
        assert np.isclose(eta[i],sum(row[t]*b.loc[t,'coefficient'] for t in b.index))
        assert np.isclose(se[i]**2,sum(row[a]*v.loc[a,c]*row[c] for a in b.index for c in b.index))
    checks=pd.DataFrame({'check':['15 exact requested recency-frequency pairs','Controls exactly equal saved medians',
        'All five raw profile columns exactly match original analysis','Original support classifications unchanged',
        'Six requested better-supported profiles retained','Covariance diagonal matches saved SEs',
        'Row-wise linear predictor and full quadratic variance verified'],'passed':True})
    if out.exists():
        for name,expected in [('predicted_probabilities.csv',results),('better_supported_profiles.csv',better.reset_index(drop=True))]:
            saved=pd.read_csv(out/name,float_precision='round_trip')
            pd.testing.assert_frame_equal(saved,expected.reset_index(drop=True),check_exact=False,rtol=1e-12,atol=1e-12)
        assert (out/'predicted_probability_report.txt').exists()
        print('Existing tables verified; no outputs overwritten.')
    else:
        out.mkdir()
        results.to_csv(out/'predicted_probabilities.csv',index=False)
        better.to_csv(out/'better_supported_profiles.csv',index=False)
        x.to_csv(out/'scenario_design_matrix.csv',index=False)
        checks.to_csv(out/'profile_verification.csv',index=False)
        support.to_csv(out/'preserved_profile_support.csv',index=False)
        controls.to_csv(out/'fixed_controls.csv',index_label='variable')
        display=results[['recency','frequency','probability','ci_lower','ci_upper','support_classification']].copy()
        display[['probability','ci_lower','ci_upper']]*=100
        report=[
            'INTERACTION MODEL: PREDICTED PROBABILITIES AT THE ORIGINAL ANALYSIS PROFILES',
            'No prior output directory existed. Uses saved interaction coefficients and full saved covariance, with no refitting. All 15 raw profiles are taken directly from the original prediction table using round-trip float parsing, not rounded reconstructed medians.',
            'Fixed AOV=286.7966666666667, product variety=26, observed tenure=463 calendar days. Exact equality verified against the saved fixed-controls table and original profile columns.',
            'Model design: [1, (recency-60)/30, frequency-3, ln(AOV), ln(variety), tenure/30, ((recency-60)/30)*(frequency-3)], reordered to saved coefficient labels. Natural logs; no offsets.',
            'COMPLETE TABLE: probabilities and pointwise 95% CIs in percent\n'+display.to_string(index=False,float_format=lambda value:f'{value:.3f}'),
            'SIX EMPHASIZED BETTER-SUPPORTED PROFILES\n'+display.loc[mask].to_string(index=False,float_format=lambda value:f'{value:.3f}'),
            'VERIFICATION\n'+checks.to_string(index=False),
            'CI METHOD: eta=x^T beta; SE(eta)=sqrt(x^T V x), using every covariance term. Probability=expit(eta); 95% CI=[expit(eta-1.959964*SE), expit(eta+1.959964*SE)]. These are intervals for conditional mean probabilities, not individual binary-outcome prediction intervals. They condition on the selected specification and fixed median values, exclude selection/misspecification uncertainty, and are pointwise rather than simultaneous.',
            'SUPPORT: Existing classifications are preserved verbatim in support_flag; the additional display labels map broader local support to Better-supported, sparse joint neighborhood to Sparse, and outside frequency-specific recency range to Extrapolated. Frequency 1 at all five recencies remains better-supported; selecting six profiles for emphasis does not relabel the 120/150-day frequency-1 profiles.',
            'The original assessment used exact frequency with recency +/-15 days, and a joint neighborhood requiring all three controls within their overall IQRs. Fewer than 10 joint neighbors was a descriptive flag, not a statistical test or guarantee of invalidity. Frequency 3 at 120/150 days is sparse. All six-invoice profiles have limited joint support at the fixed controls; 120/150 days additionally exceed its observed recency maximum of 104 days. The prior support counts are copied without reclassification.',
            'PRELIMINARY INTERPRETATION: Across the requested grid, predicted return probability decreases with longer recency at each frequency and increases with frequency at each recency. The six highlighted profiles illustrate the pattern in better-supported neighborhoods. Six-invoice/long-inactivity values are model extrapolations or sparse-profile estimates and should not be treated as representative observed customer groups. No formal probability contrasts have been computed.',
            'These are hypothetical conditional probabilities of at least one qualifying purchase during September 1–November 29, 2011, based on March–August purchasing history (with tenure from available pre-cutoff history). They are not observed segment repeat rates, individual guarantees or causal effects. Different probability slopes do not independently establish interaction evidence; the saved logit interaction remains uncertain (p=0.1126).',
            'DIAGNOSTIC LIMITATIONS: Only three customers have frequency >=6 with recency >90 days. Overall median variety 26 is low relative to six-invoice customers, whose median is 77. VIFs of 11.85 for frequency and 9.92 for the product indicate dependence; targeted omissions moved interaction p-values roughly from 0.068 to 0.214. Joint main-effect curvature p=0.0412 and exploratory nonlinear-moderation p=0.00841 leave substantive functional-form concerns. Numerical convergence does not resolve those issues. The CIs quantify coefficient uncertainty under the agreed model, not the additional uncertainty from weak support or misspecification.',
            'Marketing interpretation should be preliminary: recent and frequent purchasing characterize greater modeled return propensity at the selected profiles. These results may motivate retention hypotheses, but they do not show which customers will respond incrementally to offers, establish profitability, or justify targeting sparse extrapolated segments without further evidence.',
            'No interaction plots, formal probability contrasts, alternative specifications, formal model comparison or preferred-model selection were performed.'
        ]
        (out/'predicted_probability_report.txt').write_text('\n\n'.join(report)+'\n')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    print(results[['recency','frequency','probability','ci_lower','ci_upper','support_classification']].to_string(index=False))
    print('Exact profiles and support preserved; previous model files unchanged.')


# ==================== PROBABILITY-CONTRASTS ====================
def run_probability_contrasts(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_interaction_probability_contrasts.py."""
    from pathlib import Path
    import hashlib
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from scipy.stats import norm
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    
    
    base=interaction_root
    out = stage_output
    if out.exists():
        raise FileExistsError(f'Existing outputs require verification before any new writes: {out}')
    protected=[p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    profiles=pd.read_csv(base/'predicted_probabilities/predicted_probabilities.csv',float_precision='round_trip')
    original=pd.read_csv(final_root / 'predicted_probabilities/predicted_probabilities.csv',float_precision='round_trip')
    raw=['recency','frequency','average_order_value','product_variety','customer_tenure']
    pd.testing.assert_frame_equal(profiles[raw],original[raw],check_exact=True)
    assert profiles.support_flag.equals(original.support_flag)
    lookup={(int(r.recency),int(r.frequency)):i for i,r in profiles.iterrows()}
    # Each contrast is a signed sum of profile probabilities, with explicit references.
    specs=[]
    for f in [1,3]:
        for a,b in [(30,60),(60,90),(30,90)]:
            specs.append(('Recency',f'F={f}: R {a}→{b}',{(b,f):1,(a,f):-1}))
    for r in [30,60,90]:
        specs.append(('Frequency',f'R={r}: F 1→3',{(r,3):1,(r,1):-1}))
    for a,b in [(30,60),(60,90),(30,90)]:
        specs.append(('Difference in changes',f'R {a}→{b}: change at F=3 minus change at F=1',
            {(b,3):1,(a,3):-1,(b,1):-1,(a,1):1}))
    weights=[]
    for kind,label,entries in specs:
        c=np.zeros(len(profiles))
        for key,value in entries.items(): c[lookup[key]]=value
        weights.append(c)
    W=np.array(weights)
    rows=[]; verified=[]; probability_tables=[]; gradient_checks=[]
    for model,pred,coefpath,covpath in [
     ('interaction',profiles,base/'coefficients.csv',base/'coefficient_covariance.csv'),
     ('original',original,final_root / 'estimation/coefficients.csv',final_root / 'marginal_effects/verified_coefficient_covariance.csv')]:
        coef=pd.read_csv(coefpath,index_col='term',float_precision='round_trip')
        v=pd.read_csv(covpath,index_col='term',float_precision='round_trip').loc[coef.index,coef.index].to_numpy()
        if model=='interaction':
            x=pd.DataFrame({'const':1.,'recency_centered':(profiles.recency-60)/30,
              'frequency_centered':profiles.frequency-3,'ln_average_order_value':np.log(profiles.average_order_value),
              'ln_product_variety':np.log(profiles.product_variety),'tenure_30_days':profiles.customer_tenure/30})
            x['recency_frequency_interaction']=x.recency_centered*x.frequency_centered
        else:
            x=profiles[raw].astype(float).copy()
            x[['recency','customer_tenure']]/=30
            x[['average_order_value','product_variety']]=np.log(x[['average_order_value','product_variety']])
            x.insert(0,'const',1.)
        X=x[list(coef.index)].to_numpy(); beta=coef.coefficient.to_numpy()
        eta=X@beta; p=expit(eta)
        se_eta=np.sqrt(np.einsum('ij,jk,ik->i',X,v,X))
        zcrit=norm.ppf(.975)
        calculated=np.column_stack([p,expit(eta-zcrit*se_eta),expit(eta+zcrit*se_eta)])
        assert np.allclose(calculated,pred[['probability','ci_lower','ci_upper']],rtol=1e-11,atol=1e-12)
        assert np.allclose(np.sqrt(np.diag(v)),coef.standard_error,rtol=1e-6,atol=1e-9)
        verified.append({'model':model,'all_15_saved_predictions_and_CIs_match':True,'covariance_SEs_match':True,
                         'max_prediction_CI_absolute_difference':np.max(np.abs(calculated-pred[['probability','ci_lower','ci_upper']].to_numpy()))})
        J=(p*expit(-eta))[:,None]*X
        gradients=W@J
        effects=W@p
        for idx,(kind,label,entries) in enumerate(specs):
            g=gradients[idx]; effect=effects[idx]; se=np.sqrt(g@v@g)
            # Independent numerical check of the analytic gradient, no refit.
            numeric=[]
            for j in range(len(beta)):
                offset=np.zeros(len(beta)); offset[j]=1e-5
                numeric.append((W[idx]@expit(X@(beta+offset))-W[idx]@expit(X@(beta-offset)))/(2e-5))
            assert np.allclose(g,numeric,rtol=1e-5,atol=1e-8)
            gradient_checks.append({'model':model,'contrast':label,'max_gradient_error':np.max(np.abs(g-numeric))})
            rows.append({'model':model,'type':kind,'contrast':label,'estimate_pp':100*effect,'SE_pp':100*se,
                'ci_lower_pp':100*(effect-zcrit*se),'ci_upper_pp':100*(effect+zcrit*se),
                'z':effect/se,'p_value':2*norm.sf(abs(effect/se))})
        mask=pred.frequency.isin([1,3])&pred.recency.isin([30,60,90])
        probability_tables.append(pred.loc[mask,['recency','frequency','probability','ci_lower','ci_upper']].assign(model=model))
    results=pd.DataFrame(rows)
    # Verify corresponding original pairwise contrasts against previously completed outputs.
    old=pd.read_csv(final_root / 'predicted_probabilities/probability_differences.csv',float_precision='round_trip')
    for idx,(kind,label,entries) in enumerate(specs[:9]):
        keys=list(entries)
        if kind=='Recency':
            b,f=keys[0];a,_=keys[1]
            match=old[(old.contrast_type=='recency')&(old.fixed_value==f)&(old.from_value==a)&(old.to_value==b)]
        else:
            r,_=keys[0]
            match=old[(old.contrast_type=='frequency')&(old.fixed_value==r)&(old.from_value==1)&(old.to_value==3)]
        rr=results[(results.model=='original')&(results.contrast==label)].iloc[0]
        assert len(match)==1 and np.allclose([rr.estimate_pp,rr.ci_lower_pp,rr.ci_upper_pp],match.iloc[0][['difference_pp','ci_lower_pp','ci_upper_pp']].to_numpy(dtype=float),rtol=1e-7,atol=1e-5)
    comparison=results.pivot(index=['type','contrast'],columns='model',values='estimate_pp').reset_index()
    comparison['interaction_minus_original_pp_descriptive']=comparison.interaction-comparison.original
    probcomp=pd.concat(probability_tables).pivot(index=['recency','frequency'],columns='model',values='probability').reset_index()
    probcomp[['interaction','original']]*=100
    probcomp['interaction_minus_original_pp_descriptive']=probcomp.interaction-probcomp.original
    out.mkdir()
    results.to_csv(out/'probability_contrasts_both_models.csv',index=False)
    results[results.model.eq('interaction')].to_csv(out/'interaction_probability_contrasts.csv',index=False)
    comparison.to_csv(out/'descriptive_contrast_comparison.csv',index=False)
    probcomp.to_csv(out/'descriptive_probability_comparison.csv',index=False)
    pd.DataFrame(verified).to_csv(out/'saved_result_verification.csv',index=False)
    pd.DataFrame(gradient_checks).to_csv(out/'delta_gradient_verification.csv',index=False)
    pd.DataFrame(W,index=[s[1] for s in specs],columns=[f'R{r}_F{f}' for r,f in lookup]).to_csv(out/'contrast_weights.csv',index_label='contrast')
    colors={1:'#2463A6',3:'#D26B25',6:'#24836D'}
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    for full in [False,True]:
        fig,ax=plt.subplots(figsize=(10,6.4))
        subset=profiles if full else profiles[profiles.frequency.isin([1,3])&profiles.recency.isin([30,60,90])]
        for f,group in subset.groupby('frequency'):
            group=group.sort_values('recency'); color=colors[f]
            for a,b in zip(group.iloc[:-1].itertuples(),group.iloc[1:].itertuples()):
                flags=[a.support_classification,b.support_classification]
                style=':' if 'Extrapolated' in flags else '--' if 'Sparse' in flags else '-'
                ax.plot([a.recency,b.recency],[100*a.probability,100*b.probability],color=color,ls=style,lw=2.2,alpha=.65 if style==':' else 1)
            for row in group.itertuples():
                flag=row.support_classification
                marker='X' if flag=='Extrapolated' else 'o'
                ax.errorbar(row.recency,100*row.probability,
                    yerr=[[100*(row.probability-row.ci_lower)],[100*(row.ci_upper-row.probability)]],
                    fmt=marker,color=color,mfc=color if flag=='Better-supported' else 'white',mec=color,
                    markersize=7,capsize=4,elinewidth=1.3,alpha=.7 if flag=='Extrapolated' else 1)
        if full: ax.axvspan(105,155,color='#777777',alpha=.06)
        ax.set(xlabel='Recency — days since last qualifying purchase',ylabel='Predicted repeat purchase probability (%)',
            xticks=[30,60,90,120,150] if full else [30,60,90],ylim=(0,100),xlim=(25,155 if full else 95))
        ax.set_title('Repeat purchase likelihood across recency and frequency',loc='left',fontweight='bold',pad=24)
        ax.text(0,1.025,'All evaluated profiles · support limitations shown' if full else 'Primary view · six better-supported profiles',transform=ax.transAxes,color='#555555',fontsize=11)
        ax.grid(axis='y',alpha=.18)
        handles=[Line2D([0],[0],color=colors[f],lw=2,label=f'{f} historical invoice'+('s' if f!=1 else '')) for f in subset.frequency.unique()]
        ax.legend(handles=handles,loc='lower left',frameon=False)
        fig.text(.11,.065,'Controls: AOV 286.796667; product variety 26; observed tenure 463 days.',fontsize=9,color='#444444')
        fig.text(.11,.04,'Bars: pointwise 95% CIs. Conditional model estimates, not observed rates or causal effects.',fontsize=9,color='#444444')
        if full:
            fig.text(.11,.015,'Filled/solid: better-supported • Hollow/dashed: sparse • X/dotted: extrapolated. Shading begins beyond R=104.',fontsize=8.5,color='#444444')
        fig.tight_layout(rect=(0,.09,1,.98))
        name='supplementary_all_profiles' if full else 'primary_supported_profiles'
        fig.savefig(out/f'{name}.png',dpi=200)
        fig.savefig(out/f'{name}.svg')
        plt.close(fig)
    report=[
    'INTERACTION VISUALIZATIONS AND EXPLORATORY PROBABILITY CONTRASTS',
    'No requested output directory existed. Saved predictions, confidence intervals, profile controls and covariance SEs verified for both models. Nine original pairwise contrasts agree with the previous original-model contrast table; original-model differences-in-changes are calculated here from saved estimates without refitting. Prior empirical support classifications are unchanged.',
    'CONTROLS: AOV=286.7966666666667; variety=26; observed tenure=463 days. Agreed centering, logs and 30-day scaling are retained. Primary contrasts use only R=30,60,90 and F=1,3.',
    'DIRECTIONS: Recency contrast=p(later R,F)-p(earlier R,F). Frequency contrast=p(R,3)-p(R,1). Difference in changes=[p(later R,3)-p(earlier R,3)]-[p(later R,1)-p(earlier R,1)]. A negative difference in changes means the estimated decline is larger at three invoices. These are finite hypothetical conditional comparisons, not changes observed within the same customers over time.',
    'INTERACTION RESULTS (percentage points)\n'+results[results.model.eq('interaction')].to_string(index=False),
    'ORIGINAL RESULTS (percentage points)\n'+results[results.model.eq('original')].to_string(index=False),
    'DELTA METHOD: For each scenario, p_i=expit(x_i beta) and gradient J_i=p_i(1-p_i)x_i. For signed contrast weights c, effect=sum(c_i*p_i), g=sum(c_i*J_i), SE=sqrt(g^T V g). CI=effect +/- 1.959964*SE; z=effect/SE; p=2*Phi(-abs(z)). Multiply effects, SEs and interval endpoints by 100 for percentage points. Full covariance propagates shared parameter uncertainty across all two or four probabilities; individual probability-CI endpoints are never subtracted. Analytic gradients pass numerical central-difference verification.',
    'Tests and intervals are pointwise and exploratory, with no multiplicity adjustment. They condition on the fixed profiles and selected model, and exclude uncertainty from model selection and functional-form misspecification. Cross-model differences are descriptive only; no cross-model SEs or tests are calculated.',
    'DESCRIPTIVE PREDICTION COMPARISON (percent probabilities and percentage-point differences)\n'+probcomp.to_string(index=False),
    'DESCRIPTIVE CONTRAST COMPARISON (percentage points)\n'+comparison.to_string(index=False),
    'INTERPRETATION: Both models estimate lower repeat propensity with longer inactivity and higher propensity with three versus one invoice. The interaction model’s declines are steeper for the three-invoice profiles; examine the difference-in-changes intervals before attributing evidence to this pattern. These conditional probabilities are not observed group rates, and no causal response to waiting or increasing invoice counts is identified.',
    'NONLINEARITY: Even without an explicit interaction, logistic probabilities are nonlinear in the additive linear predictor. The derivative with respect to recency is beta_R*p*(1-p), which varies with frequency through p. Finite recency changes can consequently differ by frequency in the original model. Probability-scale difference-in-changes is a different estimand from beta_RF; neither a plot’s nonparallel lines nor its separate significant slopes establishes a log-odds interaction. The saved interaction p-value remains 0.1126.',
    'DIAGNOSTICS: Frequency/product VIFs 11.85/9.92 reflect coefficient dependence. Only three customers have frequency >=6 and recency >90; no six-invoice customer has recency beyond 104 days. All fixed-control six-invoice scenarios are sparse, with 120/150 extrapolated. Frequency-3 profiles at 120/150 are sparse. The supplementary plot distinguishes these explicitly; its shaded recency region indicates the six-invoice range limit only, not a reclassification of frequency-1 profiles. Lines merely connect evaluated profiles, not additional evaluated scenarios.',
    'Targeted omissions retained negative interaction estimates but p-values ranged approximately 0.068–0.214. Joint main-effect curvature p=0.0412 and exploratory nonlinear moderation p=0.00841 leave important specification concerns. Confidence intervals do not compensate for sparse support, influential-case dependence or misspecification. Better-supported does not mean free of these limitations.',
    'MANAGERIAL INTERPRETATION: Frequency and recency may help describe retention propensity and motivate tests of outreach timing. A probability-point contrast describes an estimated absolute change in propensity, not odds or causal uplift from an intervention. Do not assume frequent buyers respond more strongly to retention offers. Incremental-response experiments, costs and margins are needed for targeting; no business materiality threshold is supplied, so effect size alone cannot establish managerial value.',
    'No refitting, alternative specifications, formal original-versus-interaction model comparison, or preferred-model selection. Primary estimates and all earlier analytical results are preserved.'
    ]
    report.append('NUMERICAL INTERPRETATION AND MATERIALITY\nFrom 30 to 90 recency days, the interaction model estimates a 5.44-point decline at one invoice and an 8.57-point decline at three invoices. Their difference is -3.13 points (95% CI -8.38 to 2.13, p=0.243). All three difference-in-changes intervals include zero; separate significant recency declines do not establish stronger inactivity sensitivity for frequent customers. The frequency-1-to-3 advantage is estimated at 16.27, 14.86 and 13.15 points at recencies 30, 60 and 90. These are conditional associations, not incremental marketing responses.\n\nThe original model predicts 57.73/54.62/51.47 percent for frequency 1 and 73.42/70.88/68.20 percent for frequency 3 across 30/60/90 days. Interaction predictions are 57.35/54.64/51.91 and 73.62/69.51/65.05 percent. The largest absolute difference is 3.14 points, at frequency 3 and recency 90. Both models retain the same broad ordering. However, the interaction model suggests a narrowing frequency gap with inactivity, whereas the original model suggests slight widening. This descriptive difference could matter for presentation and potential targeting hypotheses, but business materiality requires a decision threshold and cost/benefit context; it is not established here.\n\nFor the original model, the 30-to-90 difference in recency changes (three invoices minus one) is +1.04 points (95% CI 0.57 to 1.52), even though its linear predictor has no interaction. This arises from the inverse-logit transformation, not evidence of an omitted or estimated log-odds product coefficient. The original-model pointwise test can therefore differ from the interaction-model difference-in-changes test without contradiction. No significance test of the cross-model difference is performed.')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    (out/'probability_contrast_report.txt').write_text('\n\n'.join(report)+'\n')
    print(results.to_string(index=False));print(probcomp.to_string(index=False));print(comparison.to_string(index=False))


# ==================== EXECUTION AND PATHS ====================
STAGES = {'estimate': run_estimate, 'diagnostics': run_diagnostics, 'conditional-odds-ratios': run_conditional_odds_ratios, 'predicted-probabilities': run_predicted_probabilities, 'probability-contrasts': run_probability_contrasts}
REQUIRED = {'estimate': [('root', 'logistic_customer_features.csv'),
              ('root', 'logistic_customer_outcomes.csv'),
              ('root', 'cleaned_outputs/online_retail_II_clean.csv'),
              ('preliminary_root', 'mixed_results/mixed_influence_all_customers.csv')],
 'diagnostics': [('root', 'logistic_customer_features.csv'),
                 ('root', 'logistic_customer_outcomes.csv'),
                 ('root', 'cleaned_outputs/online_retail_II_clean.csv'),
                 ('interaction_root', 'coefficients.csv'),
                 ('interaction_root', 'coefficient_covariance.csv'),
                 ('interaction_root', 'model_fit.csv'),
                 ('interaction_root', 'estimation_sample.csv')],
 'conditional-odds-ratios': [('interaction_root', 'coefficients.csv'),
                             ('interaction_root', 'coefficient_covariance.csv'),
                             ('final_root', 'estimation/coefficients.csv')],
 'predicted-probabilities': [('interaction_root', 'coefficients.csv'),
                             ('interaction_root', 'coefficient_covariance.csv'),
                             ('final_root',
                              'predicted_probabilities/predicted_probabilities.csv'),
                             ('final_root', 'predicted_probabilities/fixed_controls.csv'),
                             ('final_root', 'predicted_probabilities/profile_support.csv')],
 'probability-contrasts': [('interaction_root', 'coefficients.csv'),
                           ('interaction_root', 'coefficient_covariance.csv'),
                           ('interaction_root',
                            'predicted_probabilities/predicted_probabilities.csv'),
                           ('final_root',
                            'predicted_probabilities/predicted_probabilities.csv'),
                           ('final_root',
                            'predicted_probabilities/probability_differences.csv'),
                           ('final_root', 'estimation/coefficients.csv'),
                           ('final_root',
                            'marginal_effects/verified_coefficient_covariance.csv')]}
DESTINATIONS = {'estimate': '',
 'diagnostics': 'diagnostics',
 'conditional-odds-ratios': 'conditional_odds_ratios',
 'predicted-probabilities': 'predicted_probabilities',
 'probability-contrasts': 'probability_contrasts'}
GROUP = 'interaction'
DEFAULT_OUTPUT = LOGISTIC / 'interaction/results'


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
