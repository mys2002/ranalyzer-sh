"""Export the MATLAB outputs used by the Python analyses into data/matlab_outputs.npz.

Run after MATLAB/main_self_healing.m. The export lets the Python analyses run without MATLAB
and without the 290-MB workspace file; keys starting with s_ come from the stratified run,
keys starting with t_ from the release-ordered run.
"""
import os
import numpy as np
import common

assert os.path.exists(os.path.join(common.RES, "workspace_full.mat")), "run the MATLAB pipeline first"
S = common.load_stratified()
T = common.load_temporal()
out = {}
for k, v in S.items():
    out["s_" + k] = np.asarray(v)
for k, v in T.items():
    out["t_" + k] = np.asarray(v)
os.makedirs(os.path.dirname(common.NPZ), exist_ok=True)
np.savez_compressed(common.NPZ, **out)
print("wrote", common.NPZ, f"({os.path.getsize(common.NPZ)/1e6:.1f} MB, {len(out)} arrays)")
