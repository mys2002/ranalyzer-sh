"""Variant of code_change_evidence.py reported in the response letter (R1.1): count only commits or
merge-request titles whose developer-written text both names the layer and marks a fix.

Writes results_py/code_change_keywords.json. Requires OAI_GIT (see code_change_evidence.py).
"""
import json, os, re, subprocess
import numpy as np
from scipy.stats import fisher_exact
from common import *
from code_change_evidence import git, LAYERS, FIX, OAI

KW = {
    "PHY": r"\b(PHY|L1|LDPC|PUSCH|PDSCH|PUCCH|PDCCH|SRS|CSI-?RS|DMRS|PTRS|channel estimat\w*|equali[sz]\w*|"
           r"demod\w*|precod\w*|beamform\w*|USRP|fronthaul|RU|BLER|MCS|TBS|SSB|layer ?1)\b",
    "MAC": r"\b(MAC|schedul\w*|HARQ|DCI|PRB|BSR|SR|DTX|UL grant|DL grant|TDA|RB allocation|logical channel)\b",
    "RLC/PDCP": r"\b(RLC|PDCP|SDAP|GTP-?U|ARQ|reordering|segment\w*|t-reordering|polling)\b",
    "RRC/NAS": r"\b(RRC|NAS|NGAP|F1AP|E1AP|F1|E1|PDU session|reestablish\w*|reconfigur\w*|security mode|"
               r"UE context|handover|measurement)\b",
    "RA": r"\b(RA|RACH|PRACH|CBRA|CFRA|Msg ?[1-4]|MSG[1-4]|random access|preamble|contention resolution|RAR)\b",
}
KWC = {k: re.compile(v, 0 if k == "RA" else re.I) for k, v in KW.items()}


def main():
    T = load_table(); S = load_stratified()
    rel, order = release_index(T)
    pres = S["presence"]
    rows = []
    for r in range(1, len(order)):
        prev, curr = order[r - 1], order[r]
        anc = subprocess.run(["git", "-C", OAI, "merge-base", "--is-ancestor", prev, curr]).returncode == 0
        rng = f"{prev}..{curr}" if anc else f"{prev}...{curr}"
        texts = [x for x in git("log", "--no-merges", "--format=%s", rng).split("\n") if x]
        texts += re.findall(r"^\* (.+)$", git("log", "--merges", "--format=%B", rng), re.M)
        rows.append({L: sum(1 for x in texts if KWC[L].search(x) and FIX.search(x)) for L in LAYERS})
    res = {}
    intro, y = [], []
    for k, L in enumerate(LAYERS):
        for i in range(len(rows)):
            intro.append(bool(pres[i + 1, k] and not pres[i, k])); y.append(rows[i][L] > 0)
    intro, y = np.array(intro), np.array(y)
    tab = [[int((intro & y).sum()), int((intro & ~y).sum())], [int((~intro & y).sum()), int((~intro & ~y).sum())]]
    o, p = fisher_exact(tab, alternative="greater")
    res.update(T1_table=tab, T1_OR=float(o), T1_p=float(p))
    dis, z = [], []
    for k, L in enumerate(LAYERS):
        for r in range(len(order) - 1):
            if pres[r, k]:
                dis.append(not pres[r + 1, k]); z.append(rows[r][L] > 0)
    dis, z = np.array(dis), np.array(z)
    tab = [[int((dis & z).sum()), int((dis & ~z).sum())], [int((~dis & z).sum()), int((~dis & ~z).sum())]]
    o, p = fisher_exact(tab, alternative="greater")
    res.update(T2_table=tab, T2_OR=float(o), T2_p=float(p))
    os.makedirs(os.path.join(HERE, "results_py"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results_py", "code_change_keywords.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
