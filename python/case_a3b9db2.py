"""Expert-documented regression of release a3b9db2 (Section VI-F of the paper).

The RANalyzer authors attribute the degradation of a3b9db2 to PHY bugs introduced with an NVIDIA
Aerial upgrade; the fix (OAI commit 35d0314be, MR !3499, integration 2025.w27) is contained in the
next tested release, 8bf6d5d. This script prints what RANalyzer-SH reports for both releases.
Writes results_py/case_a3b9db2.json.
"""
import json, os
import numpy as np
from common import *

T = load_table(); S = load_stratified()
rel, order = release_index(T)
A, L, deg = S["alerts"], S["labels"], S["deg"]
res = {}
for h in ("a3b9db2", "8bf6d5d"):
    m = rel == order.index(h)
    a = m & A
    res[h] = dict(release_index=order.index(h) + 1, n_tests=int(m.sum()), n_alerts=int(a.sum()),
                  n_alerts_rho_degraded=int((a & deg).sum()),
                  weak_labels={SHORT[c - 1]: int(np.sum(L[a] == c)) for c in range(1, 7) if np.sum(L[a] == c)})
    if a.any():
        res[h].update(median_msg1_alerts=float(np.median(T.msg1_found.values[a])),
                      median_msg2_alerts=float(np.median(T.msg2_sent.values[a])),
                      median_msg3_received_alerts=float(np.median(T.msg3_received.values[a])),
                      median_msg1_other_tests=float(np.median(T.msg1_found.values[m & ~A])))
os.makedirs(os.path.join(HERE, "results_py"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results_py", "case_a3b9db2.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
