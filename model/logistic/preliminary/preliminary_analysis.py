"""Logistic workflow with independently selected stages.
No stage runs on import or without --stage. Use --check for read-only prerequisites.
Calculations are preserved from the archived pre-consolidation sources.
"""
from pathlib import Path
import argparse
import os

ROOT = Path(__file__).resolve().parents[3]
LOGISTIC = ROOT / "model/logistic"


# ==================== REVIEW ====================
def run_review(root, output_root, stage_output, final_root, interaction_root, preliminary_root, comparison_root):
    """Preserved analytical stage from logistic_model.py."""
    import argparse
    from pathlib import Path
    import hashlib
    import warnings
    
    import numpy as np
    import pandas as pd
    import scipy
    from scipy.optimize import linprog
    from scipy.stats import chi2
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    
    
    
    
    
    output = output_root
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    source = root / "logistic_customer_features.csv"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    data = pd.read_csv(source, dtype={"CustomerID": "string", "country": "string"}, float_precision="round_trip")
    predictors = ["recency", "frequency", "average_order_value", "product_variety", "customer_tenure"]
    required = ["CustomerID", "repeat_purchase"] + predictors
    if len(data) != 2807 or data["CustomerID"].duplicated().any() or data[required].isna().any().any():
        raise ValueError("Expected 2,807 unique eligible customers with complete model variables. No rows removed.")
    if not data["repeat_purchase"].isin([0, 1]).all() or not np.isfinite(data[predictors].to_numpy()).all():
        raise ValueError("Invalid outcomes or nonfinite predictor values.")
    logged = ["frequency", "average_order_value", "product_variety"]
    if not data[logged].gt(0).all().all():
        raise ValueError("Natural logarithms require strictly positive values; no offsets or deletions applied.")
    
    output.mkdir(parents=True)
    report_parts = []
    
    
    def report(value):
        text = value.to_string(float_format=lambda x: f"{x:.6g}") if isinstance(value, pd.DataFrame) else str(value)
        print(text, flush=True)
        report_parts.append(text)
    
    
    def nonlinear_terms(values, knots):
        """Two restricted cubic spline nonlinear terms for four fixed knots.

    The existing linear column plus these terms gives three predictor degrees
    of freedom, with linear tails. Internal scaling improves numerical stability.
    """
        z = (np.asarray(values) - knots[0]) / (knots[-1] - knots[0])
        k = (np.asarray(knots) - knots[0]) / (knots[-1] - knots[0])
        terms = []
        for knot in k[:-2]:
            term = (np.maximum(z - knot, 0) ** 3
                    - np.maximum(z - k[-2], 0) ** 3 * (k[-1] - knot) / (k[-1] - k[-2])
                    + np.maximum(z - k[-1], 0) ** 3 * (k[-2] - knot) / (k[-1] - k[-2]))
            terms.append(term)
        return np.column_stack(terms)
    
    
    def fit_model(design, response=None):
        """Unpenalized Bernoulli maximum likelihood with logit link via IRLS."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = sm.GLM(y if response is None else response, design, family=sm.families.Binomial()).fit(maxiter=200, tol=1e-10)
        return fitted, [str(w.message) for w in caught]
    
    
    y = data["repeat_purchase"].astype(int)
    n = len(data)
    raw = data[predictors].astype(float).copy()
    transformed = raw.copy()
    transformed[["recency", "customer_tenure"]] /= 30
    transformed[logged] = np.log(transformed[logged])
    mixed = transformed.copy()
    mixed["frequency"] = raw["frequency"]
    designs = {"raw": sm.add_constant(raw), "transformed": sm.add_constant(transformed), "mixed": sm.add_constant(mixed)}
    log_columns = {"raw": [], "transformed": logged, "mixed": ["average_order_value", "product_variety"]}
    null_fit, null_warnings = fit_model(pd.DataFrame({"const": np.ones(n)}))
    
    report("PRELIMINARY BINARY LOGISTIC REGRESSION — SAME FULL ESTIMATION SAMPLE")
    report(f"N={n}; repeat_purchase=1: {y.sum()}; repeat_purchase=0: {(1-y).sum()}; no missing model variables or duplicate IDs.")
    report(f"Software: pandas {pd.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, statsmodels {sm.__version__}.")
    report("Y_i | X_i ~ Bernoulli(p_i), p_i = exp(eta_i)/(1+exp(eta_i)); log(p_i/(1-p_i)) = eta_i.")
    report("Raw: eta_i = beta_0 + beta_R*recency_i + beta_F*frequency_i + beta_A*average_order_value_i "
           "+ beta_V*product_variety_i + beta_T*customer_tenure_i.")
    report("Transformed: eta_i = gamma_0 + gamma_R*(recency_i/30) + gamma_F*ln(frequency_i) "
           "+ gamma_A*ln(average_order_value_i) + gamma_V*ln(product_variety_i) + gamma_T*(customer_tenure_i/30).")
    report("Mixed: eta_i = delta_0 + delta_R*(recency_i/30) + delta_F*frequency_i "
           "+ delta_A*ln(average_order_value_i) + delta_V*ln(product_variety_i) + delta_T*(customer_tenure_i/30).")
    report("All slopes and intercepts are estimated separately in each model. Logs are natural, with no added constants.")
    report("Dividing days by 30 changes units only, not the fitted functional form. A 30-day unit is not a calendar month.")
    report("Models use unpenalized maximum likelihood and model-based asymptotic standard errors. No train/test split or deletion.")
    report("Fit statistics are in-sample descriptive comparisons, not independent predictive validation.")
    
    fits = {}
    influence_tables = {}
    fit_rows, vif_rows, diagnostic_rows, functional_rows, knot_rows = [], [], [], [], []
    for name, design in designs.items():
        fitted, fit_warnings = fit_model(design)
        fits[name] = fitted
        p = design.shape[1]
        intervals = fitted.conf_int()
        coefficients = pd.DataFrame({"coefficient": fitted.params, "standard_error": fitted.bse,
            "z": fitted.tvalues, "p_value": fitted.pvalues, "ci_lower": intervals[0], "ci_upper": intervals[1]})
        coefficients["odds_ratio_per_model_unit"] = np.exp(coefficients["coefficient"])
        # Scale-aware coefficient checks: SD-sized changes are comparable across units.
        coefficients["coefficient_per_predictor_SD"] = fitted.params * design.std()
        coefficients["SE_per_predictor_SD"] = fitted.bse * design.std()
        coefficients.to_csv(output / f"{name}_coefficients.csv")
        (output / f"{name}_model_summary.txt").write_text(fitted.summary().as_text(), encoding="utf-8")
        fit_rows.append([name, n, p, fitted.llf, -2*fitted.llf + 2*p,
                         -2*fitted.llf + np.log(n)*p, 1-fitted.llf/null_fit.llf])
        report(f"\n{name.upper()} COEFFICIENTS (units follow its specification)")
        report(coefficients)
        report(f"Warnings: {fit_warnings or 'None'}")
        for j, column in enumerate(design.columns[1:], start=1):
            vif_rows.append([name, column, variance_inflation_factor(design.to_numpy(), j)])
    
        standardized = design.copy()
        standardized[predictors] = (design[predictors] - design[predictors].mean()) / design[predictors].std()
        signed = standardized.to_numpy() * (2*y.to_numpy() - 1)[:, None]
        # Complete separation: does any coefficient vector give every signed margin >=1?
        complete = linprog(np.zeros(p), A_ub=-signed, b_ub=-np.ones(n), bounds=[(None, None)]*p, method="highs")
        # Quasi separation: all margins nonnegative with at least one positive margin.
        # Bounding coefficients fixes scale; maximizing total margin detects a nonzero separator.
        quasi = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(n), bounds=[(-1, 1)]*p, method="highs")
        if complete.status not in [0, 2] or not quasi.success:
            raise RuntimeError(f"Separation LP failed for {name}: {complete.message}; {quasi.message}")
        quasi_margin = -quasi.fun
        # Expected and observed information coincide for canonical Bernoulli logit.
        # Expected information avoids numerical 0/0 for probabilities rounded to 1.
        with warnings.catch_warnings(record=True) as influence_warning_records:
            warnings.simplefilter("always")
            influence = fitted.get_influence(observed=False)
            leverage = influence.hat_matrix_diag
            cooks = influence.cooks_distance[0]
            dfbetas = influence.dfbetas
            studentized = influence.resid_studentized
        influence_warnings = list(dict.fromkeys(str(w.message) for w in influence_warning_records))
        if not all(np.isfinite(values).all() for values in [leverage, cooks, dfbetas, studentized]):
            raise ValueError(f"Nonfinite influence diagnostics in {name}; do not interpret them.")
        influence_table = pd.DataFrame({"CustomerID": data["CustomerID"], "repeat_purchase": y,
            "fitted_probability": fitted.fittedvalues, "leverage": leverage, "cooks_distance": cooks,
            "studentized_residual": studentized, "max_abs_DFBETA": np.abs(dfbetas).max(axis=1)})
        influence_table["leverage_above_2p_over_n"] = leverage > 2*p/n
        influence_table["cooks_above_4_over_n"] = cooks > 4/n
        influence_table["DFBETA_above_2_over_sqrt_n"] = influence_table["max_abs_DFBETA"] > 2/np.sqrt(n)
        influence_tables[name] = influence_table
        influence_table.to_csv(output / f"{name}_influence_all_customers.csv", index=False)
        pd.DataFrame(dfbetas, columns=design.columns, index=data["CustomerID"]).to_csv(output / f"{name}_dfbetas.csv")
        top = influence_table.nlargest(10, "cooks_distance").merge(data[["CustomerID"] + predictors], on="CustomerID", validate="one_to_one")
        report(f"Top 10 Cook's distances, {name}:")
        report(top)
        top.to_csv(output / f"{name}_top_influence.csv", index=False)
        score = standardized.to_numpy().T @ (y.to_numpy() - fitted.fittedvalues.to_numpy())
        information = standardized.to_numpy().T @ (standardized.to_numpy() * (fitted.fittedvalues * (1-fitted.fittedvalues)).to_numpy()[:, None])
        diagnostic_rows.append({"model": name, "converged": fitted.converged,
            "iterations": fitted.fit_history["iteration"], "design_rank": np.linalg.matrix_rank(design),
            "max_abs_standardized_score": np.abs(score).max(), "information_condition_standardized": np.linalg.cond(information),
            "complete_separation": complete.success, "quasi_or_complete_separation": quasi_margin > 1e-7,
            "quasi_margin_objective": quasi_margin, "min_probability": fitted.fittedvalues.min(),
            "max_probability": fitted.fittedvalues.max(), "probabilities_below_1e_6": fitted.fittedvalues.lt(1e-6).sum(),
            "probabilities_above_1_minus_1e_6": fitted.fittedvalues.gt(1-1e-6).sum(),
            "max_leverage": leverage.max(), "leverage_above_2p_over_n": (leverage > 2*p/n).sum(),
            "max_cooks_distance": cooks.max(), "cooks_above_4_over_n": (cooks > 4/n).sum(),
            "max_abs_DFBETA": np.abs(dfbetas).max(), "DFBETA_flag_customers": influence_table["DFBETA_above_2_over_sqrt_n"].sum(),
            "finite_coefficients_and_SE": np.isfinite(coefficients[["coefficient", "standard_error"]]).all().all(),
            "max_abs_coefficient_per_SD": coefficients["coefficient_per_predictor_SD"].abs().max(),
            "max_SE_per_SD": coefficients["SE_per_predictor_SD"].max(), "fit_warnings": "; ".join(fit_warnings),
            "influence_warnings": "; ".join(influence_warnings), "all_influence_measures_finite": True})
    
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].scatter(leverage, influence_table["studentized_residual"], s=10, alpha=.5)
        axes[0].axvline(2*p/n, color="orange", linestyle="--")
        axes[0].set(xlabel="Leverage (line: 2p/n)", ylabel="Studentized Pearson residual", title=f"{name}: leverage and residuals")
        axes[1].scatter(np.arange(n), cooks, s=10, alpha=.5)
        axes[1].axhline(4/n, color="orange", linestyle="--")
        for index in influence_table.nlargest(3, "cooks_distance").index:
            axes[1].annotate(str(data.loc[index, "CustomerID"]), (index, cooks[index]), fontsize=8)
        axes[1].set(xlabel="Customer row (not time)", ylabel="Cook's distance (line: 4/n)", title=f"{name}: influential observations")
        fig.tight_layout()
        fig.savefig(output / f"{name}_influence.png", dpi=160)
        plt.close(fig)
    
        # Functional form: add two nonlinear terms per predictor to the candidate form.
        # Knot choices use X only. Frequency knots avoid tied empirical quantiles.
        flexible_design = design.copy()
        knots_by_column = {}
        for column in predictors:
            raw_knots = np.array([1., 2., 4., 8.]) if column == "frequency" else np.quantile(data[column], [.05, .35, .65, .95])
            knots = raw_knots.copy()
            if column in log_columns[name]:
                knots = np.log(raw_knots)
            elif name != "raw" and column in ["recency", "customer_tenure"]:
                knots = raw_knots / 30
            if len(np.unique(knots)) != 4:
                raise ValueError(f"Nonunique spline knots for {column}; do not silently change basis.")
            knots_by_column[column] = knots
            knot_rows.append([name, column, *raw_knots, *knots])
            terms = nonlinear_terms(design[column], knots)
            flexible_design[f"{column}_nonlinear1"] = terms[:, 0]
            flexible_design[f"{column}_nonlinear2"] = terms[:, 1]
        flexible_fit, flexible_warnings = fit_model(flexible_design)
        if not flexible_fit.converged or flexible_warnings:
            report(f"Auxiliary flexible-fit warnings for {name}: converged={flexible_fit.converged}, {flexible_warnings}")
        extra_df = np.linalg.matrix_rank(flexible_design) - np.linalg.matrix_rank(design)
        lr = 2*(flexible_fit.llf - fitted.llf)
        functional_rows.append([name, "All five predictors", extra_df, lr, chi2.sf(max(lr, 0), extra_df),
                                fitted.llf, flexible_fit.llf, flexible_fit.aic, flexible_fit.converged])
        for column in predictors:
            # Remove only this predictor's curvature while retaining flexible controls.
            reduced_design = flexible_design.drop(columns=[f"{column}_nonlinear1", f"{column}_nonlinear2"])
            reduced_fit, reduced_warnings = fit_model(reduced_design)
            extra_df = np.linalg.matrix_rank(flexible_design) - np.linalg.matrix_rank(reduced_design)
            lr = 2*(flexible_fit.llf - reduced_fit.llf)
            functional_rows.append([name, column, extra_df, lr, chi2.sf(max(lr, 0), extra_df),
                                    reduced_fit.llf, flexible_fit.llf, flexible_fit.aic,
                                    flexible_fit.converged and reduced_fit.converged and not reduced_warnings])
    
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, column in zip(axes.flat, predictors):
            # Display central 98%; every customer was included in estimation.
            grid_raw = np.linspace(*np.quantile(data[column], [.01, .99]), 150)
            median_raw = data[column].median()
            grid, median = grid_raw, median_raw
            if column in log_columns[name]:
                grid, median = np.log(grid_raw), np.log(median_raw)
            elif name != "raw" and column in ["recency", "customer_tenure"]:
                grid, median = grid_raw / 30, median_raw / 30
            contrast = pd.DataFrame(0., index=range(len(grid)), columns=flexible_design.columns)
            contrast[column] = grid - median
            nonlinear_difference = nonlinear_terms(grid, knots_by_column[column]) - nonlinear_terms([median], knots_by_column[column])
            contrast[f"{column}_nonlinear1"] = nonlinear_difference[:, 0]
            contrast[f"{column}_nonlinear2"] = nonlinear_difference[:, 1]
            effect = contrast.to_numpy() @ flexible_fit.params.to_numpy()
            se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", contrast, flexible_fit.cov_params(), contrast), 0))
            ax.plot(grid_raw, (grid-median)*fitted.params[column], color="#2463a6", label="Candidate form")
            ax.plot(grid_raw, effect, color="#d47820", label="Flexible adjusted diagnostic")
            ax.fill_between(grid_raw, effect-1.96*se, effect+1.96*se, color="#d47820", alpha=.18)
            ax.axhline(0, color="gray", linewidth=.6)
            ax.set(title=column, xlabel="Original predictor units (1st–99th percentile)", ylabel="Log-odds difference from median")
        axes.flat[-1].axis("off")
        axes.flat[0].legend(fontsize=8)
        fig.suptitle(f"{name}: adjusted functional forms; spline bands are pointwise 95% intervals")
        fig.tight_layout()
        fig.savefig(output / f"{name}_functional_forms.png", dpi=160)
        plt.close(fig)
    
    fit_table = pd.DataFrame(fit_rows, columns=["model", "n", "parameters_including_intercept", "log_likelihood", "AIC", "BIC", "McFadden_R2"])
    vifs = pd.DataFrame(vif_rows, columns=["model", "predictor", "VIF"])
    diagnostics = pd.DataFrame(diagnostic_rows)
    functional = pd.DataFrame(functional_rows, columns=["model", "nonlinearity_test", "df", "LR_statistic", "p_value", "restricted_ll", "flexible_ll", "flexible_AIC", "converged"])
    functional["Holm_p_within_five_predictor_tests"] = np.nan
    for name in designs:
        mask = functional["model"].eq(name) & functional["nonlinearity_test"].ne("All five predictors")
        functional.loc[mask, "Holm_p_within_five_predictor_tests"] = multipletests(functional.loc[mask, "p_value"], method="holm")[1]
    fit_table.to_csv(output / "model_comparison.csv", index=False)
    vifs.to_csv(output / "vif.csv", index=False)
    diagnostics.to_csv(output / "model_diagnostics.csv", index=False)
    functional.to_csv(output / "functional_form_tests.csv", index=False)
    pd.DataFrame(knot_rows, columns=["model", "predictor"] + [f"raw_knot_{j}" for j in range(1, 5)] + [f"model_scale_knot_{j}" for j in range(1, 5)]).to_csv(output / "spline_knots.csv", index=False)
    report("\nCOMPARISON OF THE THREE NON-NESTED SPECIFICATIONS — NO LR TEST BETWEEN THEM")
    report(fit_table)
    report(f"Intercept-only log-likelihood: {null_fit.llf:.6f}. AIC=-2LL+2k; BIC=-2LL+k*ln(n); McFadden R2=1-LL/LL_null.")
    report("\nPREDICTOR VIF (intercept included in auxiliary regressions, not reported as a predictor)")
    report(vifs)
    report("\nCONVERGENCE, SEPARATION AND INFLUENCE")
    report(diagnostics)
    report("Separation checked by linear programming on standardized design columns: complete separation requires all signed margins >=1;")
    report("quasi separation permits nonnegative margins with some positive. These checks do not rely only on optimizer convergence.")
    report("Influence thresholds 2p/n, 4/n and 2/sqrt(n) are review flags, not automatic exclusion rules. DFBETAs and Cook's distances")
    report("use one-step deletion approximations, which may understate very large changes. All primary fits retain every customer;")
    report("separately labeled actual case-omission refits below assess sensitivity without changing the feature dataset.")
    report("Coefficient magnitudes depend on units; SD-scaled coefficients/SEs, confidence intervals and information conditioning are supplied.")
    report("The raw model can round extreme fitted probabilities to exactly one. Influence diagnostics use expected information,")
    report("which equals observed information for canonical logit, to avoid an unstable observed-Hessian calculation. Internal influence")
    report("warnings are preserved in the diagnostic table; all returned leverage, Cook's distance, DFBETAs and residuals are checked finite.")
    report("\nADJUSTED FUNCTIONAL-FORM DIAGNOSTICS")
    report(functional)
    report("Spline diagnostics use four knots and two nonlinear terms beyond each linear component, with linear tails.")
    report("Knots are 5th/35th/65th/95th percentiles, except frequency uses 1,2,4,8 invoices to avoid repeated quantiles.")
    report("The omnibus LR test is candidate versus its own nested flexible extension (10 extra df). Individual tests remove two nonlinear")
    report("terms for one predictor from the fully flexible fit, retaining flexible controls for the other four. Holm correction covers five")
    report("predictor tests within each specification. These are exploratory auxiliary fits, not comparisons of the non-nested candidates.")
    report("Not rejecting curvature does not establish correct specification. Knot choices, correlated predictors and influential cases can affect results.")
    report("Each functional-form plot shows adjusted log-odds contrasts centered at that predictor's median, with other predictors held fixed.")
    report("Only the plot range is restricted to central 98%; fits and diagnostics retain all observations. Confidence bands are pointwise, not simultaneous.")
    report("For transformed coefficients, a doubling of frequency/AOV/variety changes log-odds by gamma*ln(2); the corresponding odds ratio is 2**gamma.")
    report("For recency/tenure, exp(gamma) is the odds ratio for 30 additional days, holding the other predictors constant.")
    report("Skewness is not a logistic-regression normality violation and alone does not justify logarithms. Functional-form evidence and substantive")
    report("interpretation, rather than individual p-values or information criteria alone, should guide the next specification decision.")
    # Compare predictions at the same raw-unit profiles, not coefficients in different units.
    def scenario_design(frame, name):
        result = frame[predictors].astype(float).copy()
        if name != "raw":
            result[["recency", "customer_tenure"]] /= 30
        for column in log_columns[name]:
            result[column] = np.log(result[column])
        return sm.add_constant(result, has_constant="add")
    
    
    report("\nESTIMATED MIXED EQUATION")
    b = fits["mixed"].params
    report(f"logit(p) = {b['const']:.8f} {b['recency']:+.8f}*(recency/30) "
           f"{b['frequency']:+.8f}*frequency {b['average_order_value']:+.8f}*ln(average_order_value) "
           f"{b['product_variety']:+.8f}*ln(product_variety) {b['customer_tenure']:+.8f}*(customer_tenure/30).")
    coefficient_rows = []
    for name, fitted in fits.items():
        for column in predictors:
            scale = "natural log" if column in log_columns[name] else ("per 30 days" if name != "raw" and column in ["recency", "customer_tenure"] else "original unit")
            coefficient_rows.append([name, column, scale, fitted.params[column], fitted.bse[column], fitted.pvalues[column]])
    coefficient_comparison = pd.DataFrame(coefficient_rows, columns=["model", "predictor", "scale", "coefficient", "SE", "p_value"])
    coefficient_comparison.to_csv(output / "coefficient_comparison.csv", index=False)
    report(coefficient_comparison)
    
    ranges = {"recency": (30, 90), "frequency": (1, 3), "average_order_value": (200, 500),
              "product_variety": (10, 50), "customer_tenure": (185, 550)}
    profiles = {}
    contrast_rows = []
    for column, (low, high) in ranges.items():
        profile = pd.DataFrame([raw.median(), raw.median()])
        profile[column] = [low, high]
        profiles[column] = profile
        for name, fitted in fits.items():
            x = scenario_design(profile, name)
            probability = np.asarray(fitted.predict(x))
            gradient = probability[1]*(1-probability[1])*x.iloc[1] - probability[0]*(1-probability[0])*x.iloc[0]
            se = np.sqrt(gradient @ fitted.cov_params() @ gradient)
            difference = probability[1]-probability[0]
            contrast_rows.append([name, column, low, high, *probability, 100*difference,
                                  100*(difference-1.96*se), 100*(difference+1.96*se)])
    contrasts = pd.DataFrame(contrast_rows, columns=["model", "predictor", "low", "high", "probability_low", "probability_high", "difference_pp", "ci_lower_pp", "ci_upper_pp"])
    contrasts.to_csv(output / "common_profile_probability_contrasts.csv", index=False)
    report("\nCOMMON-PROFILE PREDICTION CONTRASTS")
    report("Other predictors held at raw sample medians: " + str(raw.median().to_dict()))
    report(contrasts)
    report("These are conditional hypothetical profiles, not average marginal effects or causal effects. Correlated predictors mean some combinations may be uncommon. Intervals are model-based pointwise delta-method intervals.")
    fig, ax = plt.subplots(figsize=(10, 5))
    for j, name in enumerate(designs):
        rows = contrasts[contrasts.model.eq(name)]
        ax.errorbar(rows.difference_pp, np.arange(5)+(j-1)*.2,
                    xerr=[rows.difference_pp-rows.ci_lower_pp, rows.ci_upper_pp-rows.difference_pp], fmt="o", capsize=3, label=name)
    ax.set_yticks(range(5), [f"{c}: {lo} to {hi}" for c, (lo, hi) in ranges.items()])
    ax.axvline(0, color="gray", linewidth=.7)
    ax.set(xlabel="Change in predicted probability (percentage points; 95% CI)", title="Common predictor contrasts, other predictors at sample medians")
    ax.legend(); fig.tight_layout(); fig.savefig(output / "probability_contrasts.png", dpi=160); plt.close(fig)
    
    # Select cases by requested IDs and the mixed fit's three largest Cook's distances.
    selected_ids = list(dict.fromkeys(["15098", "15749"] + influence_tables["mixed"].nlargest(3, "cooks_distance")["CustomerID"].tolist()))
    characteristics = data[data.CustomerID.isin(selected_ids)].copy()
    characteristics.to_csv(output / "influential_customer_characteristics.csv", index=False)
    report("\nINFLUENTIAL CUSTOMER PURCHASING CHARACTERISTICS")
    report(characteristics)
    selected_influence = pd.concat([table[table.CustomerID.isin(selected_ids)].assign(model=name) for name, table in influence_tables.items()], ignore_index=True)
    selected_influence.to_csv(output / "selected_customer_influence_comparison.csv", index=False)
    report(selected_influence)
    report("Large observed order values alone do not establish data errors. These summaries describe retained qualifying purchases; customer tenure is observed history, not actual relationship duration.")
    
    omissions = {f"omit_{cid}": [cid] for cid in selected_ids}
    omissions["omit_15098_and_15749"] = ["15098", "15749"]
    sensitivity_rows, sensitivity_summary, sensitivity_contrasts = [], [], []
    for case, ids in omissions.items():
        keep = ~data.CustomerID.isin(ids)
        for name, design in designs.items():
            fitted, caught = fit_model(design.loc[keep], y.loc[keep])
            full = fits[name]
            change = (fitted.params-full.params)/full.bse
            prediction_change = np.asarray(fitted.predict(design)-full.predict(design))
            sensitivity_summary.append([case, name, int(keep.sum()), fitted.converged, "; ".join(caught),
                                        change.abs().max(), 100*np.abs(prediction_change).mean(), 100*np.abs(prediction_change).max()])
            for column in design.columns:
                sensitivity_rows.append([case, name, column, full.params[column], fitted.params[column], full.bse[column],
                                         fitted.bse[column], change[column], full.pvalues[column], fitted.pvalues[column]])
            for column, profile in profiles.items():
                probability = np.asarray(fitted.predict(scenario_design(profile, name)))
                sensitivity_contrasts.append([case, name, column, 100*(probability[1]-probability[0])])
    sensitivity = pd.DataFrame(sensitivity_rows, columns=["omission", "model", "term", "full_coefficient", "sensitivity_coefficient", "full_SE", "sensitivity_SE", "change_in_full_SE_units", "full_p_value", "sensitivity_p_value"])
    sensitivity.to_csv(output / "sensitivity_coefficients.csv", index=False)
    sensitivity_summary = pd.DataFrame(sensitivity_summary, columns=["omission", "model", "n", "converged", "warnings", "max_coefficient_change_in_full_SE_units", "mean_absolute_probability_change_pp", "max_absolute_probability_change_pp"])
    sensitivity_summary.to_csv(output / "sensitivity_summary.csv", index=False)
    pd.DataFrame(sensitivity_contrasts, columns=["omission", "model", "predictor", "difference_pp"]).to_csv(output / "sensitivity_probability_contrasts.csv", index=False)
    report("\nSUPPLEMENTARY ACTUAL CASE-OMISSION REFITS")
    report(sensitivity_summary)
    report(sensitivity[sensitivity.model.eq("mixed")])
    report("Omissions are temporary diagnostic fits only. Primary estimates retain all 2,807 customers. Coefficient changes use each full model's SE to account for scale; probability changes are evaluated on all original customers. No information-criterion comparison across different samples is made. Influence-selected sensitivity fits are exploratory, not independent validation.")
    
    report("\nRECOMMENDATION")
    report("Review mixed fit, conditional spline tests and actual omission stability together. AIC/BIC compare equally sized full-sample models without non-nested LR tests. Holm correction is within each model's five tests, not across the entire exploratory modeling sequence.")
    # Generate numerical summaries from this run rather than copying previous estimates.
    comparison = fit_table.set_index("model")
    for name in ["raw", "transformed"]:
        report(f"{name} minus mixed: AIC difference={comparison.loc[name, 'AIC'] - comparison.loc['mixed', 'AIC']:.3f}; "
               f"BIC difference={comparison.loc[name, 'BIC'] - comparison.loc['mixed', 'BIC']:.3f}.")
    mixed_tests = functional[functional.model.eq("mixed")].set_index("nonlinearity_test")
    omnibus_p = mixed_tests.loc["All five predictors", "p_value"]
    report(f"Mixed omnibus curvature p={omnibus_p:.4g}. Nonrejection is not proof of correct specification.")
    for column in predictors:
        row = mixed_tests.loc[column]
        report(f"Mixed {column}: curvature p={row['p_value']:.4g}, Holm p={row['Holm_p_within_five_predictor_tests']:.4g}.")
    if (comparison.loc["mixed", "AIC"] < comparison.loc[["raw", "transformed"], "AIC"]).all() and omnibus_p >= .05:
        report("Fit and omnibus diagnostics favor mixed as a working candidate, subject to influence, stability and substantive review; no model is automatically finalized.")
    else:
        report("Review the fit and curvature tables before preferring a specification; the earlier mixed-model recommendation must not be assumed to apply.")
    report("Tenure scaling changes units, not curvature. Review its conditional curve and uncertainty, especially if unadjusted and corrected tests differ.")
    for name in designs:
        rows = coefficient_comparison[coefficient_comparison.model.eq(name)]
        for row in rows.itertuples():
            direction = "positive" if row.coefficient > 0 else "negative" if row.coefficient < 0 else "zero"
            report(f"{name} {row.predictor} ({row.scale}): {direction}, coefficient={row.coefficient:.6g}, p={row.p_value:.4g}.")
        model_vifs = vifs.loc[vifs.model.eq(name), "VIF"]
        d = diagnostics.set_index("model").loc[name]
        report(f"{name}: VIF range {model_vifs.min():.3f}–{model_vifs.max():.3f}; "
               f"converged={d['converged']}; separation={d['quasi_or_complete_separation']}; "
               f"maximum leverage={d['max_leverage']:.5f}; maximum Cook's distance={d['max_cooks_distance']:.5f}; "
               f"probabilities above 1-1e-6={d['probabilities_above_1_minus_1e_6']}.")
    report("Influence thresholds are review flags, not deletion rules. Very high fitted probabilities warrant tail-prediction caution even without separation.")
    for row in characteristics.itertuples():
        report(f"Customer {row.CustomerID}: invoices={row.frequency}, spending={row.monetary:,.2f}, "
               f"AOV={row.average_order_value:,.2f}, merchandise codes={row.product_variety}, repeat_purchase={row.repeat_purchase}.")
    report("Purchasing characteristics do not establish invalid transactions. Inspect the selected-customer influence table across specifications.")
    pair_summary = sensitivity_summary[sensitivity_summary.omission.eq("omit_15098_and_15749")]
    for row in pair_summary.itertuples():
        report(f"Joint omission, {row.model}: maximum coefficient change={row.max_coefficient_change_in_full_SE_units:.3f} full-model SE; "
               f"mean/max absolute prediction change={row.mean_absolute_probability_change_pp:.3f}/{row.max_absolute_probability_change_pp:.3f} percentage points.")
    aov_pair = sensitivity[(sensitivity.omission.eq("omit_15098_and_15749")) & sensitivity.model.eq("mixed") & sensitivity.term.eq("average_order_value")].iloc[0]
    report(f"Mixed log-AOV, joint omission: coefficient {aov_pair.full_coefficient:.4f} to {aov_pair.sensitivity_coefficient:.4f}; "
           f"p={aov_pair.full_p_value:.4g} to {aov_pair.sensitivity_p_value:.4g}. Threshold crossings alone do not establish substantive reversals.")
    mixed_single = sensitivity[sensitivity.model.eq("mixed") & sensitivity.omission.ne("omit_15098_and_15749")]
    report(f"Individual mixed omissions: maximum absolute coefficient change={mixed_single.change_in_full_SE_units.abs().max():.3f} full-model SE; "
           f"coefficient sign changes={(np.sign(mixed_single.full_coefficient) != np.sign(mixed_single.sensitivity_coefficient)).sum()}.")
    for row in contrasts.itertuples():
        report(f"{row.model}, {row.predictor} {row.low:g} to {row.high:g}: {row.difference_pp:+.2f} percentage points "
               f"(95% CI {row.ci_lower_pp:.2f} to {row.ci_upper_pp:.2f}), other predictors at medians.")
    report("These contrasts are conditional associations, not causal marketing effects. Sensitivity estimates do not replace the full-sample primary estimates.")
    report("Results are observational conditional associations, not causal effects. Prior exploration, selected identifiable customers, a single")
    report("seasonal outcome window, correlated predictors and unresolved source-data validity limit generalization.")
    report("Method references: https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLMResults.html ; "
           "https://www.statsmodels.org/stable/examples/notebooks/generated/influence_glm_logit.html ; https://www.statsmodels.org/stable/pitfalls.html")
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("Source feature file unexpectedly changed.")
    report(f"Source CSV checksum unchanged. All {n:,} observations retained; no interactions, outlier removal or predictor exclusions applied.")
    (output / "mixed_model_review_report.txt").write_text("\n\n".join(report_parts) + "\n", encoding="utf-8")
    print(f"\nPreliminary models and diagnostics saved to: {output}")


# ==================== EXECUTION AND PATHS ====================
STAGES = {'review': run_review}
REQUIRED = {'review': [('root', 'logistic_customer_features.csv')]}
DESTINATIONS = {'review': ''}
GROUP = 'preliminary'
DEFAULT_OUTPUT = LOGISTIC / 'preliminary/reproduction'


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
