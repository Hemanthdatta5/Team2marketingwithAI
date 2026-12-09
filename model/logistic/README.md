# Logistic regression workflow

The selected primary model is the original five-predictor mixed specification.
The Recency × Frequency model is supplementary. This folder reorganizes the
completed work; moving files and consolidating scripts did not rerun analyses.

## Where to find the work

| Purpose | Script | Saved results |
|---|---|---|
| Preliminary raw/transformed/mixed review | [preliminary_analysis.py](preliminary/preliminary_analysis.py) | [Preliminary report](preliminary/preliminary_results/preliminary_model_report.txt), [mixed review](preliminary/mixed_results/mixed_model_review_report.txt) |
| Final primary model and interpretations | [final_model_analysis.py](final_model/final_model_analysis.py) | [Estimation](final_model/estimation/original_model_report.txt), [odds ratios](final_model/odds_ratios/odds_ratio_report.txt), [probabilities](final_model/predicted_probabilities/predicted_probability_report.txt), [marginal effects](final_model/marginal_effects/marginal_effects_report.txt) |
| Supplementary interaction analysis | [interaction_analysis.py](interaction/interaction_analysis.py) | [Summary](interaction/results/interaction_summary.md), [estimation](interaction/results/interaction_model_report.txt), [diagnostics](interaction/results/diagnostics/diagnostic_report.txt), [conditional odds ratios](interaction/results/conditional_odds_ratios/conditional_odds_ratio_report.txt), [probabilities](interaction/results/predicted_probabilities/predicted_probability_report.txt), [contrasts and plots](interaction/results/probability_contrasts/probability_contrast_report.txt) |
| Model comparison and selection | [model_comparison.py](comparison/model_comparison.py) | [Selection report](comparison/results/model_selection_report.txt), [fit table](comparison/results/model_comparison.csv), [LR test](comparison/results/likelihood_ratio_test.csv) |

[Methodology and model-selection decision](logistic_methodology.md) remain the
source of the agreed definitions. Each result folder keeps its report, tables,
figures and verification files together. Filenames within result folders are
unchanged. Historical reports describe the stage at which they were written;
the completed comparison records the subsequent final-model decision.

## Environment and unchanged inputs

Run from the `Team2marketingwithAI-synced` workspace root with its existing
Python 3.12.14 environment. Do not recreate the environment or reinstall packages
for routine execution. Inputs remain at:

- `cleaned_outputs/online_retail_II_clean.csv`
- `logistic_customer_features.csv`
- `logistic_customer_outcomes.csv`

Exploration and feature-construction files remain in their existing stage folders.
Teammates' files and `model/model.py` are unchanged.

```sh
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv/matplotlib-cache"
```

The script entry points supply these plotting defaults if not already set.
Relative command-line paths are resolved from the workspace root, not the shell's
current directory. The scripts also locate inputs correctly when invoked elsewhere.

Supported reproduction locations are inside this workspace. Keep `--output-root`
and any custom input artifact roots (`--final-root`, `--interaction-root`,
`--preliminary-root`) inside it, as in the examples below. Absolute paths inside
the workspace are acceptable; paths outside it are not supported by the current
workflow because the marginal-effects stage records a workspace-relative covariance
path. Every execution destination must still be new.

## Read-only checks and help

Running a script without `--stage`, or with `--help`, displays help and runs nothing.
`--check` checks required input paths without calculations, fitting or output writes:

```sh
.venv/bin/python -B model/logistic/final_model/final_model_analysis.py --stage all --check
.venv/bin/python -B model/logistic/interaction/interaction_analysis.py --stage all --check
.venv/bin/python -B model/logistic/comparison/model_comparison.py --stage compare --check
.venv/bin/python -B model/logistic/preliminary/preliminary_analysis.py --stage review --check
```

These checks establish prerequisite availability, not statistical validity or a
numerical reproduction. Missing inputs cause a clear error; they never trigger an
unrequested fit. On a new output tree, `--stage all --check` will report internal
artifacts not yet created; check the existing saved tree first.

## Independently executable stages

| Script | Stage | What it does |
|---|---|---|
| Preliminary | `review` | Estimates raw, transformed and mixed candidates plus the existing diagnostic/sensitivity fits; requires a new `--output-root` |
| Final model | `estimate` | Estimates only the agreed original model, verifies it against the preserved mixed review, and reuses prior diagnostics |
| Final model | `odds-ratios` | Reads saved coefficients; no fit |
| Final model | `predicted-probabilities` | Uses saved coefficients and recovers/verifies covariance; no fit |
| Final model | `marginal-effects` | Uses saved coefficients and verified/recovered covariance; no fit |
| Interaction | `estimate` | Estimates only the agreed centered interaction model |
| Interaction | `diagnostics` | Uses saved primary estimates and fits the documented supplementary sensitivity/functional-form models |
| Interaction | `conditional-odds-ratios` | Uses saved coefficients/covariance; no fit |
| Interaction | `predicted-probabilities` | Uses saved interaction estimates and original profiles/support; no fit |
| Interaction | `probability-contrasts` | Uses both models' saved estimates and predictions; produces contrasts and plots without fitting |
| Comparison | `compare` | Uses saved fit results and performs the documented LR calculation; no fit |

All stages refuse an existing destination before analytical code runs. There is no
overwrite option. Completed default destinations already exist: use `--check` to
inspect prerequisites, or an explicit **new** `--output-root` when execution is
intended. A failed future run may leave a partial output folder; it is not silently
reused or deleted.

Example: calculate only odds ratios in a new location, reading the preserved fit:

```sh
.venv/bin/python -B model/logistic/final_model/final_model_analysis.py \
  --stage odds-ratios --output-root model/logistic/reproductions/review_01/final_model
```

Example: only interaction probabilities, using preserved input artifacts:

```sh
.venv/bin/python -B model/logistic/interaction/interaction_analysis.py \
  --stage predicted-probabilities --output-root model/logistic/reproductions/review_01/interaction
```

These commands are instructions, not commands run during reorganization.
`--output-root` is the parent of the stage folders for final-model work, and the
interaction results root for interaction work. Preliminary and comparison outputs
are written directly into their supplied root.

## Modeling-stage reproduction from supplied inputs

The commands below start from the supplied customer feature/outcome CSVs and use
preserved preliminary artifacts; some stages also require the supplied cleaned
transaction CSV for preservation checks. They do not rebuild the analysis from raw
Excel transactions or reconstruct customer features and outcomes. This is not a
fully verified raw-to-results pipeline. Syntax, prerequisites, routing and saved
numerical results have been checked, but a complete execution of the consolidated
workflow has not been performed.

`--stage all` runs the stages in their listed order. It **does estimate models**
(and interaction diagnostics fit supplementary models); use it only when a full
modeling-stage reproduction is intended. It requires a new output root. For the final and
interaction scripts, subsequent stages then read earlier artifacts from that same
new root automatically.

```sh
.venv/bin/python -B model/logistic/final_model/final_model_analysis.py \
  --stage all --output-root model/logistic/reproductions/review_01/final_model

.venv/bin/python -B model/logistic/interaction/interaction_analysis.py \
  --stage all --output-root model/logistic/reproductions/review_01/interaction \
  --final-root model/logistic/reproductions/review_01/final_model

.venv/bin/python -B model/logistic/comparison/model_comparison.py \
  --stage compare --output-root model/logistic/reproductions/review_01/comparison \
  --final-root model/logistic/reproductions/review_01/final_model \
  --interaction-root model/logistic/reproductions/review_01/interaction
```

`--final-root` and `--interaction-root` select **input** artifact locations for
single-stage runs and comparison. Defaults point to the preserved results. To
continue an interrupted reproduction with one stage, explicitly select its new
input root as well as its output root. `--preliminary-root` selects a folder
containing `mixed_results/` and `preliminary_results/`; it defaults to the preserved
preliminary folder. The original-model estimation stage intentionally verifies
agreement with that adopted mixed fit.

The preliminary review script has evolved since the earliest raw/transformed-only
report. Its current `review` stage reproduces the later three-specification
workflow; it is not a claim to regenerate every historical report verbatim.
Narrative text written at earlier stages is preserved, including fixed summaries;
a fresh run with changed data would require narrative review and is outside this
migration. Human-written methodology and summary documents are not autogenerated
by `--stage all`.

## Preservation and audit record

- [migration_manifest.json](migration_manifest.json) maps every previous result
  path to its new path and records pre-migration SHA-256 hashes.
- [legacy_sources.zip](legacy_sources.zip) preserves the exact eleven previous
  script files, README and methodology before consolidation. It is an audit
  archive, not an additional active workflow; archived scripts use historical paths.
- [Migration verification](migration_verification.txt) records the checks completed
  without executing analytical stages.

Result CSVs, TXT reports and figures were moved without content changes. Relative
links and execution instructions in the active methodology and workspace README
were updated; their original versions remain in the archive. The existing
interaction summary and its links remain unchanged because its result hierarchy
was moved together.

Historical report text and checksum manifests intentionally retain the old paths
as provenance. Use the migration mapping and this guide to find their new locations.
The legacy feature-construction report text also names the old methodology path;
that script is unchanged and the current methodology is linked above. Old shell
commands and external bookmarks must be updated; compatibility symlinks and
additional wrapper scripts were not introduced.
