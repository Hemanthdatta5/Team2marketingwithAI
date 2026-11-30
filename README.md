# Team2marketingwithAI-synced

## Online Retail II logistic regression: reproducible setup

This section governs the current logistic analysis. The legacy brewery notes below
are retained for the team; their pipeline files are not currently present.

Open `Team2marketingwithAI-synced` as the workspace and run commands from its
root. Use its existing **Python 3.12.14** environment. Do not recreate the
environment or reinstall dependencies as part of routine setup.

For a macOS/Linux terminal, including terminals outside VS Code:

```sh
pwd  # must end in Team2marketingwithAI-synced
source .venv/bin/activate
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv/matplotlib-cache"
mkdir -p "$MPLCONFIGDIR"
.venv/bin/python --version
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
```

`MPLCONFIGDIR` provides a writable, ignored location for Matplotlib configuration
and font caches. Set these variables before importing plotting libraries. These
shell exports apply to the current terminal and its child processes; repeat them
in each new external terminal. They do not alter analytical scripts.

The shared `.vscode/settings.json` selects `${workspaceFolder}/.venv` as the
portable interpreter-directory default and supplies both Matplotlib variables in
new integrated terminals on macOS, Linux, and Windows. VS Code can retain an older
interpreter selection: use **Python: Select Interpreter → Enter interpreter path**
and choose this workspace's `.venv/bin/python` if needed, then open a new terminal.
The directory default supports a locally created Windows environment too, whose
executable would be `.venv\Scripts\python.exe`; the current environment is macOS.
Notebook kernels and separately configured launchers must also use the intended
interpreter and receive the environment variables before importing Matplotlib.

`requirements.txt` pins the logistic libraries and transitive dependencies and
preserves the team's `plotnine` dependency. Packages are installed in this
workspace's `.venv`, with system site packages disabled. The environment depends
on the available base Python runtime; it is not relocatable between machines.
Its `pyvenv.cfg` retains historical creation-command paths, while its interpreter
symlink targets the installed base runtime. Do not use those historical paths to
run commands or access another workspace. If a real compatibility issue arises,
report it before rebuilding or reinstalling anything.

`.gitignore` excludes virtual environments, Python and Matplotlib caches, local
`.env` files, notebook checkpoints, and personal editor/OS files. It preserves the
legacy `brewery_sales_cleaned.csv` exclusion while sharing VS Code settings.

### Current logistic inputs

- Cleaned transactions: `cleaned_outputs/online_retail_II_clean.csv`.
- Customer features: `logistic_customer_features.csv`.
- Customer outcomes: `logistic_customer_outcomes.csv`.

Use these existing inputs. Keep raw data, analytical scripts, datasets, and
completed results unchanged during configuration maintenance. Exploration and
feature-construction scripts resolve the cleaned input from `cleaned_outputs`;
model scripts read the customer features from the workspace root. Customer IDs
must be loaded as strings. Environment verification does not require reading or
reconstructing these datasets.

### Preserved logistic results

- [Preliminary results](model/preliminary_logistic_results/preliminary_model_report.txt):
  complete raw/transformed estimates and diagnostics, with the reasoning for the
  subsequent mixed specification (20 files).
- [Mixed review](model/mixed_logistic_results/mixed_model_review_report.txt):
  all three specifications, spline diagnostics, influence and sensitivity analysis,
  probability contrasts and recommendations (35 files).
- [Methodology](model/logistic_methodology.md): snapshot and purchase-event decisions.
- [Analysis script](model/logistic_model.py): reproducible calculations and reporting.

The retained folders previously ended in `20261130_084356_745812` and
`20261130_085318_911023`, respectively. All their file contents were preserved.
The incomplete preliminary run ending `084222_523739`, superseded preliminary run
ending `084242_577300`, and duplicate mixed run ending `085238_143942` were removed
only after comparing their contents with the retained runs. The later reports
supersede their narrative; no unique analytical results were discarded.

### Future execution and output policy

Environment setup does not run preprocessing, feature construction, or models.
When a new model execution is explicitly intended, use a descriptive, new output
directory (relative paths are resolved from the project root):

```sh
.venv/bin/python model/logistic_model.py --output-dir model/reviews/mixed_reproduction_v1
```

This command estimates the existing models and sensitivity fits; **it was not run
during this maintenance task**. It requires the existing customer feature CSV.
The script now requires `--output-dir` and refuses an existing destination before
reading data or fitting models. There is no automatic timestamped folder creation
or overwrite option. Keep all completed result folders as immutable records;
use a new named review only for a substantive change or deliberate reproduction.
A failed run can still leave a partial folder; inspect it before deciding on cleanup.

Numerical recommendation summaries are generated from calculated tables rather
than copied constants. This changes reporting only; specifications, fitting,
splines, thresholds and sensitivity definitions remain unchanged. Historical reports
were not regenerated. The 2,807-customer eligibility assertion remains intentional.

The saved raw-model influence warnings about division by zero/invalid multiplication
remain documented. The script uses expected information and verifies finite influence
measures; the warnings do not disappear simply by selecting the correct interpreter.
Missing-import editor warnings, in contrast, arise from selecting an environment
without the required libraries. No models were re-estimated to validate this setup.

### Adopted original model

The mixed specification has now been adopted and re-estimated as the original model.
See [methodological decisions](model/logistic_methodology.md#adopted-original-logistic-regression-model) and
[original results](model/original_logistic_results/original_model_report.txt).
Run `.venv/bin/python model/logistic_original.py` only when a new original-model
execution is intended; it refuses to overwrite the completed output directory.
This original-only script does not perform the broader review script's odds-ratio,
prediction, or case-omission analyses. Prior review results remain preserved.


### Completed odds-ratio reporting

See `model/original_logistic_odds_ratios/odds_ratio_report.txt` for the completed
interpretation. `.venv/bin/python model/logistic_odds_ratios.py` reads the saved
original coefficients without refitting, but refuses to overwrite its existing
output directory. Likewise, `logistic_original.py` refuses its existing destination.
These commands document the scripts; do not delete or rename completed output
folders merely to rerun them. A future execution requires an explicitly agreed
output plan. No analytical script is part of environment verification.

## Legacy brewery project notes (historical)

The following team notes are preserved for reference. The named brewery pipeline
scripts are absent from this workspace. These setup and execution examples are
not instructions for the current logistic analysis; use the configuration above.

Python workspace for the brewery sales marketing analytics project.

### Legacy setup

From the project directory, run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
```

In VS Code, install the Microsoft Python extension if needed. Use **Python: Select
Interpreter** to select `.venv/bin/python`. The workspace settings provide this
default and set the plotting backend to `Agg` in new integrated terminals.

### Legacy project layout

- `explore/explore.py`: exploration
- `preprocess/preprocess.py`: preprocessing
- `features/features.py`: feature engineering
- `model/model.py`: modeling
- `run_clean_and_validate.py`: existing data cleaning pipeline
- `validate_brewery_sales.py`: existing cleaned-data validation

The four stage scripts start empty. Use pandas for preprocessing and plotnine for
visualizations. Before importing plotting libraries in scripts, set the backend:

```python
import matplotlib
matplotlib.use("Agg")
```

Save plots as image files. Keep raw data unchanged and place new data files in the
project root.

### Legacy pipeline execution

Data processing is optional and is not part of environment setup. The default
source is a large remote dataset and requires internet access:

```sh
python run_clean_and_validate.py
python validate_brewery_sales.py
```

To clean a local source instead:

```sh
python run_clean_and_validate.py --source brewery_sales_raw.csv
```

The cleaning script creates `brewery_sales_cleaned.csv` and refuses to overwrite
an existing output CSV. Both scripts write their corresponding JSON reports in
the current directory; running them replaces the existing reports. The standalone
validation script also accesses the remote source for a five-row comparison.
