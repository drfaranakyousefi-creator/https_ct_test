# CT-HTTPS v4 – open data + HTTPS re-implementation

Split-learning vital-sign estimation (CT-HTTPS) compared on identical patient-level splits with
HTTPS (re-implemented), GRU, LSTM, a centralised Transformer, an MLP, linear regression and the
training mean, on two OPEN cohorts:

| Cohort id | Source | Setting | Access |
|---|---|---|---|
| `mimicwdb` | MIMIC-III Waveform Database Matched Subset v1.0, bedside-monitor numerics, doi:10.13026/c2294b | ICU, Boston | PhysioNet Open Access |
| `vitaldb` | VitalDB v1.0.0, Solar8000 numerics, doi:10.13026/czw8-9p62 | Surgery, Seoul | CC BY 4.0 |

Targets: SpO2, invasive mean arterial pressure (BP) and respiratory rate, each estimated from the
other monitored signals (HR, RR or SpO2, non-invasive BP, temperature for VitalDB).

## How to run (Faranak's Google Colab)

1. Upload `ct_https_v4.zip` to `MyDrive/ct_https_v4/`.
2. Open `run_colab_v4.ipynb` in Colab, choose a GPU runtime if available, **Run all**.
3. Send back only `MyDrive/ct_https_v4/work/results_summary.zip`.

Every step is resumable. The data download (`open_data.py`) caches each patient on Drive.

## Files

| File | Purpose |
|---|---|
| `open_data.py` | v4: downloads and prepares both open cohorts into one CHARTEVENTS-style CSV + manifest |
| `new_dataset.py` | cleaning, strict-past windows, patient-level split, normalisation |
| `Train_simulation.py`, `client_net.py`, `server_net.py`, `transmitter_simulation.py` | CT-HTTPS (three-segment split learning) |
| `baselines.py` | baselines; v4 adds `https` (HTTPS/HTPS re-implementation, see docstring) |
| `privacy_attack.py` | input-reconstruction and label-recovery attacks |
| `ablation.py` | experiment runner (resumable, one JSON per run) |
| `dataset_audit.py`, `make_report.py` | data audit and every table/figure from the run logs |
| `tests/` | synthetic-data tests |

The original MIMIC-III Clinical Database (CHARTEVENTS) path still works: `--cohorts carevue metavision`
with a licensed `CHARTEVENTS.csv`.
