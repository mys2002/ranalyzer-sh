"""Independent, developer-side evidence for the weak categories (R1.1, R1.2, R2, R3.2, R3.4).

For every pair of consecutively tested OAI releases, we list the commits that OAI developers merged
between them (git history of the public OAI repository), map each commit to the gNB-side protocol
layers whose source files it modifies, and flag commits whose developer-written subject marks them as
fixes. We then ask, without using any KPI:
  (T1) observation: is a weak category newly *introduced* in release r more often preceded by
       gNB code changes in the corresponding layer than in intervals without an introduction?
  (T2) recovery measure: when a category *disappears* between r and r+1, did developers merge a fix
       in that layer in the same interval, more often than when the category persists?
  (T3) specificity: among the five layers, how does the predicted category's layer rank in
       relative change activity during the introduction interval (1 = most active; 3 = chance)?

Requires a clone of https://github.com/OPENAIRINTERFACE/openairinterface5g (blobless clone suffices):
    git clone --filter=blob:none --bare https://github.com/OPENAIRINTERFACE/openairinterface5g oai.git
    OAI_GIT=/path/to/oai.git python code_change_evidence.py
Writes results_py/oai_interval_layer_changes.csv and results_py/code_change_evidence.json.
"""
import json, os, re, subprocess
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from common import *

OAI = os.environ.get("OAI_GIT", os.path.join(HERE, "oai.git"))
OUT = os.path.join(HERE, "results_py"); os.makedirs(OUT, exist_ok=True)
LAYERS = ["PHY", "MAC", "RLC/PDCP", "RRC/NAS", "RA"]          # taxonomy categories 1..5

EXCLUDE = re.compile(r"(NR_UE|_UE/|/UE_|nr_ue|nrUE|LTE|lte_|SIMULATION|ci-scripts/|^doc/|docker|"
                     r"openair1/SCHED/|SCHED_UE|NB_IoT|openair2/LAYER2/MAC/|openair2/LAYER2/RLC/|"
                     r"PDCP_v10|rlc_v2|openair2/RRC/LTE|ENB_APP|S1AP|MME_APP|X2AP|M2AP|M3AP|"
                     r"openair3/NAS|openair2/RRC/NAS|/tests?/|unitary|\.md$|\.txt$|\.conf$|\.ya?ml$)",
                     re.I)
RA_PAT = re.compile(r"(prach|rach|_RA\.|scheduler_RA|nr_ra_)", re.I)


def layer_of(path):
    if EXCLUDE.search(path):
        return None
    if RA_PAT.search(path) and (path.startswith("openair1/") or path.startswith("openair2/LAYER2/NR_MAC")):
        return "RA"
    if path.startswith(("openair1/PHY/", "openair1/SCHED_NR/", "radio/", "nfapi/",
                        "openair2/NR_PHY_INTERFACE/", "executables/nr-gnb", "executables/nr-ru")):
        return "PHY"
    if path.startswith(("openair2/LAYER2/NR_MAC_gNB/", "openair2/LAYER2/NR_MAC_COMMON/")):
        return "MAC"
    if path.startswith(("openair2/LAYER2/nr_rlc/", "openair2/LAYER2/nr_pdcp/", "openair2/SDAP/",
                        "openair3/ocp-gtpu/")):
        return "RLC/PDCP"
    if path.startswith(("openair2/RRC/NR/", "openair3/NGAP/", "openair2/F1AP/", "openair2/E1AP/")):
        return "RRC/NAS"
    return None


FIX = re.compile(r"\b(fix\w*|bug\w*|hotfix|regression|revert\w*|crash\w*|segfault|correct\w*|wrong|"
                 r"broken|avoid\w*|prevent\w*|repair\w*|issue)\b", re.I)


def git(*args):
    return subprocess.run(["git", "-C", OAI] + list(args), capture_output=True, text=True, check=True).stdout


def interval_changes(prev, curr):
    anc = subprocess.run(["git", "-C", OAI, "merge-base", "--is-ancestor", prev, curr]).returncode == 0
    rng = f"{prev}..{curr}" if anc else f"{prev}...{curr}"
    log = git("log", "--no-merges", "--name-only", "--format=@@%H|%s", rng)
    commits, files = [], []
    for block in log.split("@@")[1:]:
        lines = [l for l in block.strip().split("\n") if l.strip()]
        sha, subj = lines[0].split("|", 1)
        commits.append((sha, subj, lines[1:]))
    row = dict(n_commits=len(commits), ancestor=anc)
    for L in LAYERS:
        touch = [c for c in commits if any(layer_of(f) == L for f in c[2])]
        row[f"c_{L}"] = len(touch)
        row[f"f_{L}"] = sum(bool(FIX.search(c[1])) for c in touch)
    # developer-written merge-request titles listed in the integration merge commits
    mrs = re.findall(r"^\* (.+)$", git("log", "--merges", "--format=%B", rng), re.M)
    row["n_mr_titles"] = len(mrs)
    return row


def main():
    T = load_table(); S = load_stratified()
    rel, order = release_index(T)
    pres = S["presence"]                                  # 65 x 6, weak categories per release
    rows = []
    for r in range(1, len(order)):
        row = dict(release=r + 1, prev=order[r - 1], curr=order[r])
        row.update(interval_changes(order[r - 1], order[r]))
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "oai_interval_layer_changes.csv"), index=False)
    res = dict(n_intervals=len(D), commits_total=int(D.n_commits.sum()),
               commits_median=float(D.n_commits.median()),
               mr_titles_total=int(D.n_mr_titles.sum()))
    for L in LAYERS:
        res[f"share_intervals_touching_{L}"] = float(np.mean(D[f"c_{L}"] > 0))
        res[f"share_intervals_fix_{L}"] = float(np.mean(D[f"f_{L}"] > 0))

    # relative activity of layer L in interval r: commits touching L / median over intervals
    rel_act = {L: D[f"c_{L}"].values / max(np.median(D[f"c_{L}"].values), 1) for L in LAYERS}

    # T1 introductions (r = 2..65); interval index i = r-2 covers (r-1 -> r)
    intro, touch, actv = [], [], []
    for k, L in enumerate(LAYERS):
        for i in range(len(D)):
            r = i + 1                                     # 0-based release index of 'curr'
            intro.append(bool(pres[r, k] and not pres[r - 1, k]))
            touch.append(D[f"c_{L}"].iat[i] > 0)
            actv.append(rel_act[L][i])
    intro, touch, actv = map(np.array, (intro, touch, actv))
    tab = [[int((intro & touch).sum()), int((intro & ~touch).sum())],
           [int((~intro & touch).sum()), int((~intro & ~touch).sum())]]
    OR, p = fisher_exact(tab, alternative="greater")
    res["T1_table"] = tab; res["T1_p_touch_given_intro"] = tab[0][0] / max(sum(tab[0]), 1)
    res["T1_p_touch_given_nointro"] = tab[1][0] / max(sum(tab[1]), 1)
    res["T1_OR"] = float(OR); res["T1_p"] = float(p)
    res["T1_relact_intro_median"] = float(np.median(actv[intro]))
    res["T1_relact_nointro_median"] = float(np.median(actv[~intro]))
    # permutation test on mean relative activity (shuffle intervals within each layer)
    rng = np.random.RandomState(42)
    obs = actv[intro].mean() - actv[~intro].mean()
    n = len(D); cnt = 0; B = 5000
    for _ in range(B):
        perm = np.concatenate([rng.permutation(n) + k * n for k in range(len(LAYERS))])
        a = actv[perm]
        cnt += (a[intro].mean() - a[~intro].mean()) >= obs
    res["T1_relact_diff"] = float(obs); res["T1_relact_perm_p"] = (cnt + 1) / (B + 1)
    res["T1_n_intro"] = int(intro.sum())

    # T3 specificity: rank of the introduced category's layer among the 5 (1 = most active)
    ranks = []
    for k, L in enumerate(LAYERS):
        for i in range(len(D)):
            r = i + 1
            if pres[r, k] and not pres[r - 1, k]:
                a = np.array([rel_act[M][i] for M in LAYERS])
                ranks.append(1 + np.sum(a > a[k]) + 0.5 * (np.sum(a == a[k]) - 1))
    ranks = np.array(ranks)
    res["T3_mean_rank"] = float(ranks.mean()); res["T3_n"] = int(len(ranks))
    # null: uniform random category among the 5 for each introduction interval
    null = []
    intro_int = [i for k in range(5) for i in range(len(D)) if pres[i + 1, k] and not pres[i, k]]
    for _ in range(B):
        rr = []
        for i in intro_int:
            k = rng.randint(5)
            a = np.array([rel_act[M][i] for M in LAYERS])
            rr.append(1 + np.sum(a > a[k]) + 0.5 * (np.sum(a == a[k]) - 1))
        null.append(np.mean(rr))
    null = np.array(null)
    res["T3_null_mean"] = float(null.mean()); res["T3_p"] = float((np.sum(null <= ranks.mean()) + 1) / (B + 1))

    # T2 disappearance vs. fix commits in the same layer (transitions r -> r+1, categories 1..5)
    dis, fix, fixany = [], [], []
    for k, L in enumerate(LAYERS):
        for r in range(len(order) - 1):
            if pres[r, k]:
                dis.append(not pres[r + 1, k])
                fix.append(D[f"f_{L}"].iat[r] > 0)        # interval r -> r+1 is row r
                fixany.append(D[f"c_{L}"].iat[r] > 0)
    dis, fix, fixany = map(np.array, (dis, fix, fixany))
    tab2 = [[int((dis & fix).sum()), int((dis & ~fix).sum())],
            [int((~dis & fix).sum()), int((~dis & ~fix).sum())]]
    OR2, p2 = fisher_exact(tab2, alternative="greater")
    res["T2_n_transitions"] = int(len(dis)); res["T2_n_disappear"] = int(dis.sum())
    res["T2_table"] = tab2; res["T2_OR"] = float(OR2); res["T2_p"] = float(p2)
    res["T2_p_fix_given_disappear"] = tab2[0][0] / max(sum(tab2[0]), 1)
    res["T2_p_fix_given_persist"] = tab2[1][0] / max(sum(tab2[1]), 1)
    res["T2_p_change_given_disappear"] = float(fixany[dis].mean())
    res["T2_p_change_given_persist"] = float(fixany[~dis].mean())
    json.dump(res, open(os.path.join(OUT, "code_change_evidence.json"), "w"), indent=1, default=float)
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
