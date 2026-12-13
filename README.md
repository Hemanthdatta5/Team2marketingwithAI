# Team2marketingwithAI-synced

## Online Retail II logistic regression: reproducible setup

This section governs the current logistic analysis. The legacy brewery notes below
are retained for the team; their pipeline files are not currently present.

Open this repository as the workspace and run commands from its root. On
Windows, run `.\setup_windows.ps1` once to create the local `.venv` and install
the pinned dependencies. The setup script uses the Python launcher when it is
available and configures Matplotlib for non-interactive output.

If PowerShell blocks local scripts, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then run:

```powershell
.\setup_windows.ps1
```

For later sessions:

```powershell
.\.venv\Scripts\Activate.ps1
```

The repository's scripts use relative paths based on the project root, so run
them from this folder.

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

### Logistic analysis: navigation and execution

The logistic modeling work now lives in [model/logistic](model/logistic/README.md).
Four stage-selectable scripts cover preliminary review, the final model and its
interpretations, the supplementary interaction analysis, and model comparison.
See the [workflow guide](model/logistic/README.md) for stage commands, dependency
locations, preservation records and deliberate reproduction into new destinations.

- [Final model](model/logistic/final_model/estimation/original_model_report.txt)
- [Interaction summary](model/logistic/interaction/results/interaction_summary.md)
- [Model selection](model/logistic/comparison/results/model_selection_report.txt)
- [Methodology](model/logistic/logistic_methodology.md)

Safe prerequisite checks (no analysis or output writes):

```sh
.venv/bin/python -B model/logistic/final_model/final_model_analysis.py --stage all --check
.venv/bin/python -B model/logistic/interaction/interaction_analysis.py --stage all --check
```

No stage runs without an explicit `--stage`. Existing outputs are protected.
Estimation and full-workflow stages must only be used when a model execution is
intended; reorganization did not run them. Use a new `--output-root` for deliberate
reproduction. Previous README instructions, historical folder naming details and
standalone sources are preserved in `model/logistic/legacy_sources.zip`.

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
