"""Logistic workflow with independently selected stages.
No stage runs on import or without --stage. Use --check for read-only prerequisites.
Calculations are preserved from the archived pre-consolidation sources.
"""
from pathlib import Path
import argparse
import os

ROOT = Path(__file__).resolve().parents[3]
LOGISTIC = ROOT / "model/logistic"


# ==================== COMPARE ====================
def run_compare(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_model_comparison.py."""
    from pathlib import Path
    import hashlib
    import numpy as np
    import pandas as pd
    from scipy.stats import chi2
    
    
    out = stage_output
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    protected=[p for p in (root/'model').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    protected += [root/'logistic_customer_features.csv',root/'logistic_customer_outcomes.csv']
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    base=root/'model'
    a=pd.read_csv(final_root / 'estimation/model_fit.csv',float_precision='round_trip').iloc[0]
    b=pd.read_csv(interaction_root / 'model_fit.csv',float_precision='round_trip').iloc[0]
    features=pd.read_csv(root/'logistic_customer_features.csv',dtype={'CustomerID':'string'},float_precision='round_trip')
    cols=['CustomerID','repeat_purchase']
    reference=features[cols].sort_values('CustomerID').reset_index(drop=True)
    checks=[]
    for name,path in [('outcome file',root/'logistic_customer_outcomes.csv'),
     ('adopted mixed-fit historical sample',preliminary_root / 'mixed_results/mixed_influence_all_customers.csv'),
     ('interaction estimation sample',interaction_root / 'estimation_sample.csv')]:
        data=pd.read_csv(path,dtype={'CustomerID':'string'},usecols=cols)
        assert len(data)==2807 and not data.CustomerID.duplicated().any()
        pd.testing.assert_frame_equal(reference,data[cols].sort_values('CustomerID').reset_index(drop=True))
        checks.append({'check':name+' exact IDs/outcomes match original feature-file sample','passed':True})
    assert len(reference)==2807 and reference.repeat_purchase.sum()==1693
    original_coef=pd.read_csv(final_root / 'estimation/coefficients.csv',index_col=0,float_precision='round_trip')
    mixed_coef=pd.read_csv(preliminary_root / 'mixed_results/mixed_coefficients.csv',index_col=0,float_precision='round_trip')
    assert np.allclose(original_coef,mixed_coef[original_coef.columns],rtol=1e-10,atol=1e-10)
    assert a.n==b.n==2807 and a.null_log_likelihood==b.null_log_likelihood
    assert np.allclose(features.recency/30,(features.recency-60)/30+2)
    assert np.allclose(features.frequency,(features.frequency-3)+3)
    checks += [{'check':'Original saved coefficients match adopted mixed fit','passed':True},
     {'check':'Same N and intercept-only likelihood','passed':True},
     {'check':'Centered main effects reconstruct original columns with intercept','passed':True}]
    rows=[]
    for label,row in [('Original',a),('Recency × Frequency',b)]:
        rows.append({'model':label,'n':int(row.n),'parameters_including_intercept':int(row.parameters_including_intercept),
          'log_likelihood':row.log_likelihood,'McFadden_R2':row.McFadden_R2,'AIC':row.AIC,'BIC':row.BIC,
          'LL_difference_from_original':row.log_likelihood-a.log_likelihood,
          'pseudo_R2_difference_from_original':row.McFadden_R2-a.McFadden_R2,
          'AIC_difference_from_original':row.AIC-a.AIC,'BIC_difference_from_original':row.BIC-a.BIC})
    table=pd.DataFrame(rows)
    lr=2*(b.log_likelihood-a.log_likelihood)
    df=int(b.parameters_including_intercept-a.parameters_including_intercept)
    p=float(chi2.sf(lr,df))
    lrt=pd.DataFrame([{'null':'beta_RF = 0 (original additive logit)',
     'alternative':'beta_RF != 0 (agreed interaction logit)','LR_statistic':lr,'df':df,'p_value':p,
     'alpha':.05,'reject_null_at_5pct':p<.05,'conclusion':'Insufficient evidence of improved fit from the added interaction at 5%'}])
    assert df==1 and lr>=0
    report=[
    'ORIGINAL VERSUS RECENCY × FREQUENCY LOGISTIC MODEL: COMPARISON AND SELECTION',
    'RECOMMENDATION: Retain the original five-predictor mixed specification as the final primary explanatory logistic model. Preserve the interaction model as supplementary exploratory evidence. This decision combines limited incremental fit, uncertainty, parsimony, diagnostic limitations, interpretability and the conditional-association research objective; it is not a claim that the interaction is exactly zero or the original form is true.',
    '1. COMPARABILITY AND NESTING',
    'Both fits use the same 2,807 identifiable customers and binary repeat_purchase outcomes (1,693 repeat; 1,114 non-repeat), observation March 1–August 31, 2011, and outcome September 1–November 29, 2011. Both use unpenalized Bernoulli maximum likelihood, logit link, GLM IRLS (maxiter=200, tol=1e-10), model-based SEs and Wald inference, without a random split or exclusions. Estimation scripts and saved methodology document these common settings. IDs/outcomes were compared exactly against the feature file, outcome file, historical adopted mixed-fit manifest and interaction manifest. The original script used every feature-file row; the saved original coefficients match the adopted mixed fit.',
     pd.DataFrame(checks).to_string(index=False),
    'Let u=R/30, v=F, R_c=u-2, F_c=v-3. Under beta_RF=0, a_0+a_R*u+a_F*v equals (a_0+2*a_R+3*a_F)+a_R*R_c+a_F*F_c. Logged AOV/variety and scaled tenure columns are unchanged. Thus the original design is exactly the centered main-effect design with an intercept, and setting the single interaction coefficient to zero recovers the original model family. Centering is an invertible reparameterization, not a different sample or an additional model restriction; the comparison has one degree of freedom.',
    '2. SAVED FIT COMPARISON\n'+table.to_string(index=False),
    'Log-likelihood: larger (less negative) means better maximized in-sample likelihood; adding a freely estimated nested term cannot reduce it. McFadden pseudo-R2=1-LL/LL_null measures relative log-likelihood improvement over the common intercept-only model, not percentage of outcome variance explained or predictive accuracy. AIC=-2LL+2k and BIC=-2LL+k*ln(n) balance fit against parameter count; lower is favored under each criterion.',
     f'Interaction LL improves by {b.log_likelihood-a.log_likelihood:.6f}, with pseudo-R2 rising by {b.McFadden_R2-a.McFadden_R2:.6f}. AIC changes by {b.AIC-a.AIC:.6f}: a very small numerical advantage for the interaction, insufficient on its own to distinguish a substantively better model. BIC increases by {b.BIC-a.BIC:.6f}, favoring the original under its stronger complexity penalty. Parameter counts include the intercept: six versus seven. Neither criterion alone dictates selection.',
    'LIKELIHOOD RATIO TEST\n'+lrt.to_string(index=False),
     f'LR=2*(LL_interaction-LL_original)={lr:.6f}, evaluated against chi-square(1), p={p:.6f}. At alpha=.05, do not reject beta_RF=0. The extra parameter does not provide statistically significant improvement under the usual asymptotic likelihood assumptions. This is not proof of no moderation. The LR p-value and prior Wald interaction p=.1126 answer related questions through different approximations and need not be identical. Prior same-sample model exploration and unresolved specification concerns qualify nominal test inference.',
    '3. EXPLANATORY AND MANAGERIAL USEFULNESS',
    'Both models retain the broad pattern of lower repeat propensity with longer recency and higher propensity with frequency, variety and observed tenure. AOV remains positive but uncertain (original p=.0804; interaction p=.1017). In the original model, ORs are 0.8811 per 30 recency days and 1.4220 per invoice. Full-sample average discrete changes are -2.510 percentage points for +30 recency days, +6.779 for +1 invoice, +0.208/+1.505 for +10%/doubling AOV, +0.496/+3.571 for +10%/doubling variety, and +0.615 for +30 tenure days. These are distinct from local derivative AMEs and remain subject to the saved supported-subset qualifications, especially recency, tenure and fractional variety changes. No interaction-model AMEs were calculated or inferred.',
    'The interaction coefficient is -0.046324 (SE .029199; 95% CI -.103554 to .010905; p=.1126). Its recency ORs at frequencies 1/3/6 are .8959/.8167/.7107; frequency ORs at recencies 30/60/90 are 1.4408/1.3755/1.3133. All those conditional associations exclude no association at 5%, but that does not establish that the associations differ across profiles.',
    'At the six better-supported median-control profiles, both models give the same broad probability ordering. The largest previously calculated probability difference is 3.14 points at frequency 3/recency 90. Over recency 30→90, the interaction model estimates declines of 5.44 points at one invoice and 8.57 at three invoices; the difference is -3.13 points (95% CI -8.38 to 2.13; p=.243). All three interaction-model differences in changes include zero. This does not provide persuasive additional evidence of differential inactivity sensitivity. Business materiality of a few probability points depends on costs, margins and decisions, none established by these models.',
    'The original model also produces probability-scale differences in changes through the nonlinear inverse-logit link despite constant additive log-odds slopes. Consequently, retaining the original model does not imply identical absolute probability changes for every customer. Odds ratios, conditional probabilities, derivative AMEs and finite discrete changes describe different quantities and should not be interchanged. Propensity is not response to an intervention, profitability or customer lifetime value; no final marketing recommendations are developed here.',
    '4. RELIABILITY AND MODEL SELECTION',
    'Both models converged in seven iterations with finite estimates and no detected complete/quasi separation. Numerical success alone is not specification adequacy. Original VIFs were 1.057–1.607; interaction VIFs rise to 11.85 for frequency, 9.92 for the product and 3.31 for recency, making separate conditional slopes less precise. This is a contextual concern, not an automatic VIF-based deletion rule.',
    'Original influence checks retained all observations: the largest selected single-omission coefficient shift was about .397 original-model SE, and joint omission of 15098/15749 moved AOV p=.0804 to .0449. Thus AOV inference remains fragile. Interaction targeted omissions retained negative interaction estimates but moved p-values about .068–.214, with all CIs including zero. Sparse-tail customer 17504 and recently active frequent non-repeaters were influential. Neither model is free of influence concerns.',
    'Original omnibus spline curvature p=.149, with no individual rejection after Holm correction, supports its use as a working form without proving it correct; tenure unadjusted p=.0269 (Holm .134) remains a caveat. For the interaction model, omnibus main-effect curvature p=.0412 and exploratory nonlinear moderation p=.00841 raise unresolved concerns, though no individual main effect rejects after Holm correction. These are existing diagnostic checks, not fresh candidate-model selection; their interpretation is exploratory and limited by joint support.',
    'Only three customers have frequency >=6 and recency >90 days. Six-invoice median-control profiles are sparse and 120/150-day versions extrapolate beyond the observed maximum of 104 days. This limits reliable evidence about the very customer combinations motivating moderation. The same data-support limitations also constrain original-model predictions; choosing a simpler form does not cure extrapolation.',
    'The interaction has a plausible theoretical rationale, but its small likelihood gain, inconclusive LR/Wald and probability-difference evidence, extra parameter, increased dependence, sparse support and unresolved curvature do not justify retaining it as the primary model for this explanatory task. The original provides a simpler interpretation of the five distinct purchasing dimensions, while its existing probability and marginal-effect analyses already convey heterogeneous absolute probability changes. The recommendation is therefore based on the combined evidence, not merely AIC, BIC, pseudo-R2 or a significance cutoff.',
    '5. RECOMMENDED COMPLETE ESTIMATED MODEL',
    'Y_i | X_i ~ Bernoulli(p_i)\nlog[p_i/(1-p_i)] = -1.88111819 - 0.12654966*(R_i/30) + 0.35207242*F_i + 0.11048191*ln(A_i) + 0.26403850*ln(V_i) + 0.03122919*(T_i/30).',
    'R=calendar-day recency; F=qualifying observation invoice count; A=average order value; V=merchandise product variety; T=observed calendar-day tenure. Natural logs without offsets. All five predictors and all 2,807 customers remain retained, including theoretically relevant AOV despite uncertain individual inference. This model addresses conditional associations between purchasing characteristics and a subsequent 90-day repeat outcome, consistent with the team research question; it does not identify causal effects.',
    'LIMITATIONS AND SUPPLEMENTARY EVIDENCE: Missing-ID selection, incomplete purchase histories, observed rather than true tenure, retained extreme/repeated records, unmeasured factors, one seasonal cohort and prior same-sample specification exploration remain. No independent predictive validation was conducted. Nominal CIs and p-values do not account for the entire selection process. The original model is the recommended explanatory specification for this dataset, not a proven data-generating model or validated deployment model.',
    'The interaction estimates, diagnostics, conditional ORs and probability plots remain supplementary exploratory evidence: they document a theoretically plausible but inconclusive moderation hypothesis and illuminate where evidence is sparse. They should not be presented as proof of no interaction or as proof that frequent customers are more responsive to retention actions. All previous primary estimates and supplementary outputs remain intact. Final marketing recommendations are deferred.',
    ]
    assert all(hashlib.sha256(pth.read_bytes()).hexdigest()==h for pth,h in hashes.items())
    out.mkdir()
    table.to_csv(out/'model_comparison.csv',index=False)
    lrt.to_csv(out/'likelihood_ratio_test.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'comparability_verification.csv',index=False)
    report.append('Preservation verified before the separately authorized methodology update: previous model files and customer datasets retain identical SHA-256 hashes. Neither model was refitted and no additional specification was estimated.')
    (out/'model_selection_report.txt').write_text('\n\n'.join(report)+'\n')
    print(table.to_string(index=False));print(lrt.to_string(index=False))


# ==================== EXECUTION AND PATHS ====================
STAGES = {'compare': run_compare}
REQUIRED = {'compare': [('root', 'logistic_customer_features.csv'),
             ('root', 'logistic_customer_outcomes.csv'),
             ('final_root', 'estimation/coefficients.csv'),
             ('final_root', 'estimation/model_fit.csv'),
             ('interaction_root', 'model_fit.csv'),
             ('interaction_root', 'estimation_sample.csv'),
             ('preliminary_root', 'mixed_results/mixed_influence_all_customers.csv'),
             ('preliminary_root', 'mixed_results/mixed_coefficients.csv')]}
DESTINATIONS = {'compare': ''}
GROUP = 'comparison'
DEFAULT_OUTPUT = LOGISTIC / 'comparison/results'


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
