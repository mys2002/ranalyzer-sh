# Data folder of the MATLAB pipeline

`processed-dataset.csv` (not included) is the public RANalyzer OTA dataset: 8,611 downlink UDP iPerf3 tests from 65 OpenAirInterface releases (November 2023 to December 2025), one row per test, 84 columns (4 identifiers and 80 numeric features).

| Property | Value |
|---|---|
| Source | https://github.com/wineslab/RANalyzer-Dataset |
| Commit | `32253c890fd05761c7fa205428c2571554f8bd6c` |
| SHA-256 | `39285b531ff24612afba1057c54610e5df130b498eb24e8966fe3e4ee3f7069a` |
| License | CC-BY-4.0 |

Get it with `bash scripts/fetch_data.sh` from the repository root, or with `download_dataset` in MATLAB. Note that `download_dataset` takes the current `main` branch, which may differ from the commit above.

The optional file `expert_labels.csv`, with columns `log_id` and `fault_category` (a category name such as `RA_procedure` or an id from 1 to 6), overrides the weak labels of the listed tests and marks them as expert-labeled. See `../../expert_annotation/README.md`.
