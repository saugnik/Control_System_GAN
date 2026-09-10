"""
Figure generation. Filenames match the \\includegraphics keys in the manuscript
and are written to figures/ as PDF (for pdflatex) and PNG (for quick viewing).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import config as cfg

CHANNEL_LABELS = ["$x_c$ (m)", "$\\dot{x}_c$ (m/s)", "$\\theta$ (rad)",
                  "$\\dot{\\theta}$ (rad/s)", "$u$ (N)"]


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(cfg.FIG_DIR, f"{name}.{ext}"),
                    bbox_inches="tight", dpi=150)
    plt.close(fig)


def roc(curves, name="fig_roc"):
    """curves: list of (label, labels, scores)."""
    from sklearn.metrics import roc_curve, roc_auc_score

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, y, s in curves:
        if len(set(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, linewidth=1.6,
                label=f"{label} (AUC {roc_auc_score(y, s):.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, name)


def score_distributions(scores, labels, threshold, name="fig_scores"):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(float(np.min(scores)), float(np.percentile(scores, 99)), 60)

    ax.hist(scores[labels == 0], bins=bins, alpha=0.65, label="healthy", color="#2c7fb8")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.65, label="faulty", color="#d95f0e")
    ax.axvline(threshold, color="k", linestyle="--", linewidth=1.3,
               label=f"$\\tau^* = {threshold:.4f}$")

    ax.set_xlabel("Reconstruction score $a_R(\\mathbf{x})$")
    ax.set_ylabel("Windows")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, name)


def detection_delay(times, scores, threshold, t_f, t_d, name="fig_delay"):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(times, scores, linewidth=1.2, color="#1f78b4", label="$a(t)$")
    ax.axhline(threshold, color="k", linestyle="--", linewidth=1.0, label="$\\tau^*$")
    ax.axvline(t_f, color="#e31a1c", linewidth=1.4, label="fault onset $t_f$")
    if t_d is not None:
        ax.axvline(t_d, color="#33a02c", linestyle="-.", linewidth=1.4,
                   label="detection $t_d$")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Anomaly score")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, name)


def training_losses(history, name="fig_loss"):
    """Per-iteration curves; a per-epoch average hides the min-max oscillation."""
    fig, ax = plt.subplots(figsize=(7, 4))
    it = np.arange(len(history["d_loss"]))

    ax.plot(it, history["d_loss"], linewidth=0.6, alpha=0.75,
            color="#e74c3c", label="Discriminator")
    ax.plot(it, history["g_loss"], linewidth=0.6, alpha=0.75,
            color="#2ecc71", label="Generator")
    ax.axhline(2 * np.log(2), color="k", linestyle=":", linewidth=1.1,
               label="$2\\ln 2 \\approx 1.386$")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, name)


def severity(sweeps, name="fig_severity"):
    """sweeps: {fault: (severities, aucs)}."""
    fig, axes = plt.subplots(1, len(sweeps), figsize=(5 * len(sweeps), 4))
    if len(sweeps) == 1:
        axes = [axes]

    for ax, (fault, (sev, auc)) in zip(axes, sweeps.items()):
        ax.plot(sev, auc, "o-", linewidth=1.6, color="#1f78b4")
        ax.axhline(0.5, color="k", linestyle="--", linewidth=0.8)
        ax.set_title(fault.replace("_", " "))
        ax.set_xlabel("severity")
        ax.set_ylabel("ROC AUC")
        ax.set_ylim(0.4, 1.02)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, name)


def correction(healthy, faulty, corrected, name="fig_correction"):
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    t = np.arange(len(healthy)) * cfg.TS

    for i, ax in enumerate(axes.flat):
        if i >= cfg.N_FEATURES:
            ax.axis("off")
            continue
        ax.plot(t, healthy[:, i], color="black", linewidth=1.6, label="healthy")
        ax.plot(t, faulty[:, i], color="#e31a1c", linewidth=1.1, alpha=0.8, label="faulty")
        ax.plot(t, corrected[:, i], color="#33a02c", linewidth=1.4, label="corrected")
        ax.set_title(CHANNEL_LABELS[i])
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8)

    fig.tight_layout()
    _save(fig, name)


def closed_loop(results, name="fig_closedloop"):
    """results: {label: run_loop output}."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    styles = {"healthy": ("black", "-"), "fault": ("#e31a1c", "-"),
              "gan": ("#33a02c", "-"), "model": ("#1f78b4", "--")}

    for label, res in results.items():
        t = np.arange(len(res["states"])) * cfg.TS
        color, ls = styles.get(label, ("gray", "-"))
        ax.plot(t, res["states"][:, 0], color=color, linestyle=ls,
                linewidth=1.5, label=label)
        if label == "fault":
            ax.axvline(res["t_f"] * cfg.TS, color="gray", linestyle=":", linewidth=1.0)

    ref = list(results.values())[0]["reference"][0]
    ax.axhline(ref, color="k", linestyle="--", linewidth=0.9, label="reference")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cart position $x_c$ (m)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, name)
