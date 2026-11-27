#!/usr/bin/env bash
# Python companion analyses of the revision (Sections V-D, V-I, VI-B, VI-C, VI-E, VI-F; Fig. 2; Table VIII).
# Inputs: MATLAB/data/processed-dataset.csv (scripts/fetch_data.sh) and either the MATLAB results
# (MATLAB/results after main_self_healing.m) or data/matlab_outputs.npz (included).
# code_change_evidence.py also needs a clone of the OAI repository (set OAI_GIT, see README).
set -euo pipefail
cd "$(dirname "$0")"
python3 verify_port.py
python3 alerts_and_ci.py
python3 temporal_diagnosis.py
python3 imputation_sensitivity.py
python3 make_fig_confusion.py
python3 case_a3b9db2.py
if [ -n "${OAI_GIT:-}" ] && [ -d "$OAI_GIT" ]; then
  python3 code_change_evidence.py
  python3 code_change_keywords.py
else
  echo "OAI_GIT not set: skipping code_change_evidence.py (reference output in ../expected/results_py)"
fi
python3 check_against_expected.py
