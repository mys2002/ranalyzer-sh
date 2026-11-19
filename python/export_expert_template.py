"""Write expert_annotation/alerts_to_label.csv: the alerts of the stratified run, with what an
expert needs to find the raw gNB log of each test, and an empty column for the expert's category.

The weak label and the classifier's prediction are written to a separate key file so that the
annotation can be blinded (give annotators alerts_to_label.csv only).
"""
import os
import numpy as np
import pandas as pd
from common import *

T = load_table(); S = load_stratified()
rel, order = release_index(T)
OUT = os.path.join(HERE, "..", "expert_annotation"); os.makedirs(OUT, exist_ok=True)
A = S["alerts"]
idx = np.where(A)[0]
split = np.where(S["train"], "train", np.where(S["val"], "val", "test"))
pred = np.zeros(len(T), int); pred[S["test_idx"]] = S["y_pred"]
blind = pd.DataFrame({
    "log_id": T["log_id"].values[idx], "git_hash": T["git_hash"].values[idx],
    "release_index": rel[idx] + 1, "split": split[idx],
    "rho_degraded": S["deg"][idx].astype(int),
    "expert_category": "", "expert_confidence_1to3": "", "expert_notes": ""})
blind.to_csv(os.path.join(OUT, "alerts_to_label.csv"), index=False)
key = pd.DataFrame({"log_id": T["log_id"].values[idx],
                    "weak_label": [CLASSES[l - 1] for l in S["labels"][idx]],
                    "classifier_prediction": [CLASSES[p - 1] if p > 0 else "" for p in pred[idx]]})
key.to_csv(os.path.join(OUT, "answer_key_do_not_share.csv"), index=False)
print(len(blind), "alerts;", int((split[idx] == "test").sum()), "in the test split")
