"""Fig. 2 of the revised manuscript: weak-label agreement matrices, stratified vs. release-ordered.

Reads the test-set weak labels and predictions of both MATLAB runs (see common.py) and writes
figures/fig02_agreement_matrices.{pdf,png}.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import HERE, load_stratified, load_temporal

OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
LAB = ["PHY", "MAC", "RLC/PDCP", "RRC/NAS", "RA", "Cross"]


def cm(yt, yp):
    M = np.zeros((6, 6), int)
    for a, b in zip(yt, yp):
        M[a - 1, b - 1] += 1
    return M


def panel(ax, M, title, ylab=True):
    R = M / np.maximum(M.sum(1, keepdims=True), 1)
    ax.imshow(R, cmap="Greys", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            if M[i, j] > 0:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if R[i, j] > 0.55 else "black")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(LAB, fontsize=6.5, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(LAB if ylab else [], fontsize=6.5)
    ax.set_xlabel("Predicted category", fontsize=7); ax.set_title(title, fontsize=7)
    ax.tick_params(length=2, pad=1.5)
    for s in ax.spines.values():
        s.set_linewidth(0.5)


def main():
    S, T = load_stratified(), load_temporal()
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.15))
    panel(axs[0], cm(S["y_true"], S["y_pred"]), "(a) Stratified, 59 alerts")
    panel(axs[1], cm(T["y_true"], T["y_pred"]), "(b) Release-ordered, 135", ylab=False)
    axs[0].set_ylabel("Weak label", fontsize=7)
    plt.tight_layout(pad=0.2, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig02_agreement_matrices.{ext}"), dpi=600)


if __name__ == "__main__":
    main()
