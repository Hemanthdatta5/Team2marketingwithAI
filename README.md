# Team2marketingwithAI

## Online Retail II logistic regression: reproducible setup

This section governs the current logistic analysis. The legacy brewery notes below
are retained for the team; their pipeline files are not currently present.

Use **Python 3.12** (this environment uses 3.12.14), rather than the system Python
3.14 selected previously in VS Code. From the project root, on macOS/Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv/matplotlib-cache"
python -m pip check
```

For this machine the environment has already been created and installed; activate
it rather than recreating it. It was created with the available Codex Python 3.12.14
interpreter. Packages are installed in the project `.venv`, without temporary
dependency paths or system site packages. Like other virtual environments it still
depends on its base Python installation. If that installation is removed, recreate
`.venv` using an installed Python 3.12 and the pinned requirements. Do not commit or
copy `.venv` between machines. Windows uses `.venv\Scripts\python.exe` instead.

`requirements.txt` pins the original logistic library versions and the installed
transitive dependencies. It also preserves the legacy `plotnine` dependency.
The installed combination was checked with imports and `pip check`; models were
not rerun during environment setup. Other operating systems may require compatible
wheels or build tools; cross-platform numerical identity has not been tested.

Workspace settings default to `.venv/bin/python`. VS Code may retain an earlier
interpreter selection: use **Python: Select Interpreter → Enter interpreter path**
and choose this project's `.venv/bin/python` if the status bar still shows Python
3.14. Open a new terminal after changing the selection. The macOS terminal settings
also select a writable Matplotlib cache inside the ignored environment directory.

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
python model/logistic_model.py --output-dir model/reviews/mixed_reproduction_v1
```

This command estimates the existing models and sensitivity fits; **it was not run
during this maintenance task**. It requires the existing customer feature CSV.
The script now requires `--output-dir` and refuses an existing destination before
reading data or fitting models. There is no automatic timestamped folder creation
or overwrite option. Keep the two completed result folders as immutable records;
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

Python workspace for the brewery sales marketing analytics project.

## Setup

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

## Project layout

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

## Run the existing pipeline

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

### Adopted original model

The mixed specification has now been adopted and re-estimated as the original model.
See [methodological decisions](model/logistic_methodology.md#adopted-original-logistic-regression-model) and
[original results](model/original_logistic_results/original_model_report.txt).
Run `.venv/bin/python model/logistic_original.py` only when a new original-model
execution is intended; it refuses to overwrite the completed output directory.
This original-only script does not perform the broader review script's odds-ratio,
prediction, or case-omission analyses. Prior review results remain preserved.
