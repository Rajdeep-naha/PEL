#!/usr/bin/env python3
"""Build supplementary figures from the experiment CSVs.

The script does not fabricate observations. It reads the paired seed-level
results and diagnostics written by the repository's experiment pipeline.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def paired_summary(results_path):
    rows = pd.read_csv(results_path)
    required = {"modality", "dataset", "method", "seed", "label_fraction", "final_test_accuracy"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError("Missing columns in rerun results: {}".format(sorted(missing)))

    paired = []
    for (modality, dataset, fraction), group in rows.groupby(["modality", "dataset", "label_fraction"]):
        pivot = group.pivot_table(
            index="seed", columns="method", values="final_test_accuracy", aggfunc="first"
        )
        if not {"finetune", "pel_frozen"}.issubset(pivot.columns):
            continue
        diffs = (pivot["finetune"] - pivot["pel_frozen"]).dropna().to_numpy(dtype=float)
        if len(diffs) < 2:
            continue
        mean = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
        half_width = float(student_t.ppf(0.975, len(diffs) - 1) * se)
        paired.append({
            "modality": modality,
            "dataset": dataset,
            "fraction": float(fraction),
            "n_seeds": int(len(diffs)),
            "mean_gap_pp": 100.0 * mean,
            "half_width_pp": 100.0 * half_width,
            "seed_gaps_pp": 100.0 * diffs,
        })
    return paired


def plot_transfer_schematic(out_path):
    """Copy the maintained, hand-laid-out SVG schematic into the output folder."""
    source_path = os.path.join(
        os.path.dirname(__file__), "..", "docs", "figures",
        "transfer_learning_mechanism.svg",
    )
    source_path = os.path.abspath(source_path)
    out_path = os.path.abspath(out_path)
    if source_path != out_path:
        shutil.copy2(source_path, out_path)


def plot_budget_gaps(paired, out_path):
    modalities = ["vision", "audio", "text"]
    datasets_by_modality = {
        "vision": ["imagenet100", "cifar100"],
        "audio": ["speechcommands", "fsdkaggle2018"],
        "text": ["ag_news", "dbpedia"],
    }
    fractions = [0.01, 0.10, 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), sharey=True)
    x = np.arange(len(fractions))
    index = {(r["dataset"], r["fraction"]): r for r in paired}

    all_values = [r["mean_gap_pp"] for r in paired]
    all_edges = [abs(r["mean_gap_pp"]) + r["half_width_pp"] for r in paired]
    bound = max([abs(v) for v in all_values] + all_edges + [5]) * 1.18

    for ax, modality in zip(axes, modalities):
        for dataset in datasets_by_modality[modality]:
            vals, errs = [], []
            for fraction in fractions:
                r = index.get((dataset, fraction))
                if r is None:
                    vals.append(np.nan)
                    errs.append(np.nan)
                else:
                    vals.append(r["mean_gap_pp"])
                    errs.append(r["half_width_pp"])
            ax.errorbar(x, vals, yerr=errs, marker="o", linewidth=1.8,
                        capsize=3, label=dataset.replace("_", " "))
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.set_xticks(x, ["1%", "10%", "100%"])
        ax.set_title(modality.capitalize(), weight="bold")
        ax.set_xlabel("Label budget")
        ax.grid(axis="y", alpha=0.22)
        ax.set_ylim(-bound, bound)
    axes[0].set_ylabel("Fine-tuning − frozen test accuracy (percentage points)")
    axes[-1].legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle("Paired transfer gap across label budgets", fontsize=15, weight="bold")
    fig.text(0.5, 0.01,
             "Points are five-seed means where available; bars are paired 95% Student-t intervals.",
             ha="center", fontsize=8.5, color="#667085")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_alignment_uncertainty(paired, diagnostics_path, out_path):
    diag = pd.read_csv(diagnostics_path)
    required = {"dataset", "label_fraction", "seed",
                "offline_probe_pretrained_test_accuracy",
                "offline_probe_finetuned_test_accuracy"}
    missing = required - set(diag.columns)
    if missing:
        raise ValueError("Missing diagnostic columns: {}".format(sorted(missing)))

    a = diag.copy()
    a["alignment_gain_pp"] = 100.0 * (
        a["offline_probe_finetuned_test_accuracy"]
        - a["offline_probe_pretrained_test_accuracy"]
    )
    a = a.groupby(["dataset", "label_fraction"], as_index=False)["alignment_gain_pp"].mean()

    merged = []
    for row in paired:
        d = a[(a.dataset == row["dataset"]) & (a.label_fraction == row["fraction"])]
        if len(d) == 0:
            continue
        merged.append({
            "dataset": row["dataset"],
            "fraction": row["fraction"],
            "A": float(d.iloc[0]["alignment_gain_pp"]),
            "h": float(row["half_width_pp"]),
            "gamma": float(d.iloc[0]["alignment_gain_pp"]) / max(float(row["half_width_pp"]), 1e-8),
        })

    fig, ax = plt.subplots(figsize=(9.2, 7.0))
    for modality_marker, datasets in [
        ("o", ["imagenet100", "cifar100"]),
        ("s", ["speechcommands", "fsdkaggle2018"]),
        ("^", ["ag_news", "dbpedia"]),
    ]:
        for r in merged:
            if r["dataset"] in datasets:
                ax.scatter(r["A"], r["h"], s=68, marker=modality_marker)
                label = "{} {}".format(r["dataset"].replace("_", " "), int(round(r["fraction"] * 100)))
                ax.annotate(label, (r["A"], r["h"]), xytext=(5, 5),
                            textcoords="offset points", fontsize=7.7)
    maxv = max([r["A"] for r in merged] + [r["h"] for r in merged] + [1]) * 1.12
    minx = min([r["A"] for r in merged] + [-1]) * 1.12
    ax.plot([minx, maxv], [minx, maxv], linestyle="--", linewidth=1.2,
            label=r"$A=h$ (diagnostic threshold $\hat{\Gamma}=1$)")
    ax.axvline(0, linestyle=":", linewidth=1)
    ax.set_xlim(minx, maxv)
    ax.set_ylim(min(0, minx), maxv)
    ax.set_xlabel("Offline-probe alignment gain A (percentage points)")
    ax.set_ylabel("Paired 95% CI half-width h (percentage points)")
    ax.set_title("Alignment gain versus paired uncertainty", fontsize=14, weight="bold")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.text(0.5, 0.015,
             "Below the diagonal: A > h (fine-tuning side). Above: positive but unresolved. Left of zero: frozen side.",
             ha="center", fontsize=8.5, color="#667085")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results",
                        help="Directory containing rerun_results.csv and rerun_diagnostics.csv")
    parser.add_argument("--toy-results-dir", default="toy_crossover_outputs",
                        help="Directory produced by figure1_theoretical_crossover.py")
    parser.add_argument("--output-dir", default="docs/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.results_dir, "rerun_results.csv")
    diagnostics_path = os.path.join(args.results_dir, "rerun_diagnostics.csv")
    if not os.path.isfile(results_path):
        raise FileNotFoundError(
            "{} not found. Run the experiment matrix or pass --results-dir.".format(results_path)
        )
    if not os.path.isfile(diagnostics_path):
        raise FileNotFoundError(
            "{} not found. Fine-tuning diagnostics are required for the alignment plot.".format(diagnostics_path)
        )

    paired = paired_summary(results_path)
    plot_transfer_schematic(os.path.join(args.output_dir, "transfer_learning_mechanism.svg"))
    plot_budget_gaps(paired, os.path.join(args.output_dir, "paired_gap_by_budget.png"))
    plot_alignment_uncertainty(
        paired, diagnostics_path,
        os.path.join(args.output_dir, "alignment_vs_uncertainty.png")
    )

    toy_csv = os.path.join(args.toy_results_dir, "toy_crossover_results.csv")
    if not os.path.isfile(toy_csv):
        raise FileNotFoundError(
            "{} not found. First run scripts/figure1_theoretical_crossover.py.".format(toy_csv)
        )
    # Keep the static explanatory plots. No frame-based GIF is generated.
    for name in (
        "toy_crossover_observed_gap.png",
        "toy_crossover_theory_term.png",
        "toy_crossover_winner_map.png",
    ):
        source = os.path.join(args.toy_results_dir, name)
        if not os.path.isfile(source):
            raise FileNotFoundError(
                "{} not found. Re-run scripts/figure1_theoretical_crossover.py.".format(source)
            )
        shutil.copy2(source, os.path.join(args.output_dir, name))

    print("Generated supplementary figures in {}".format(os.path.abspath(args.output_dir)))
    for name in sorted(os.listdir(args.output_dir)):
        print(" - {}".format(name))


if __name__ == "__main__":
    main()