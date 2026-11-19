"""Check that the Python re-implementation reproduces the MATLAB category scores and weak labels.

Prints the largest absolute difference of the category scores and the share of identical weak
labels for the stratified and the release-ordered runs (reported in Section V-I of the paper).
"""
import json, os
import numpy as np
from common import *

T = load_table()
S, M = load_stratified(), load_temporal()
res = {}
for name, run, train in (("stratified", S, S["train"]), ("release_ordered", M, S["t_train"])):
    cs = cat_scores(T, train)
    lab = weak_labels(T, cs, run["alerts"])
    res[name] = dict(max_abs_score_diff=float(np.abs(cs - run["catScores"]).max()),
                     n_alerts=int(run["alerts"].sum()),
                     identical_labels=int(np.sum(lab[run["alerts"]] == run["labels"][run["alerts"]])))
    print(name, res[name])
    assert res[name]["max_abs_score_diff"] < 1e-9 and res[name]["identical_labels"] == res[name]["n_alerts"]
os.makedirs(os.path.join(HERE, "results_py"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results_py", "verify_port.json"), "w"), indent=1)
print("OK: weak labels reproduced exactly")
