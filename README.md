# Manning discharge with seasonal roughness

Discharge at the virtual station from SWOT water surface elevation and slope with Manning's equation, Q = (1/n) A R^(2/3) sqrt(S). Calibrates n by season against gauge discharge, tests how sensitive Q is to n, and estimates daily WSE and discharge between overpasses.

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `manning_seasonal_n_app.py` | Streamlit app: builds one table per date from profile, WSE, slope and gauge data, calibrates n (single and seasonal), bootstraps and leave-one-out validates, checks stage dependence of n and width agreement, and exports all tables. | numbered CSV tables (`01_...` to `09_...`) |
| `hydraulics.py` | Cross-section geometry: A, P, R and top width at a given water level. | used by the app and `n_sensitivity.py` |
| `n_calibration_daily_wse.py` | Step 2 of the station: n character with leave-one-out scores, daily WSE between overpasses, and daily Q with a dynamic slope correction. | `n_summary.csv`, `daily_wse.csv`, `daily_q.csv`, `metrics.csv`, figures |
| `n_sensitivity.py` | Q versus n for representative dates per season, and Q_sim / Q_gauge versus n for all measured dates. | `sens_Q_vs_n.png`, `sens_ratio_vs_n.png`, `sens_inputs.csv` |

## Data

`data/` holds the two small tables used by `n_sensitivity.py`: `master_profile.csv` (cross-section) and `final_wse_slope_table.csv` (66 dates with WSE, slope and gauge discharge). `n_calibration_daily_wse.py` takes its own paths from the `CONFIG` block (SWOT slope table, gauge CSV, profile).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
streamlit run manning_seasonal_n_app.py
python n_calibration_daily_wse.py
python n_sensitivity.py
```

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
