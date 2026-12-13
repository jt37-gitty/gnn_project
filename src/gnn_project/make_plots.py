"""Summarize experiment CSV files and create presentation-ready figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


COLORS = {"GCN": "#3366cc", "GraphSAGE": "#dc3912", "GPR-GNN": "#109618"}


def mean_std(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    return (frame.groupby(["dataset", "model"], as_index=False)[metric]
            .agg(mean="mean", std="std"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="outputs")
    args = parser.parse_args()
    root = Path(args.output_root)
    results_path = root / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError(f"Run experiments first; missing {results_path}")
    results = pd.read_csv(results_path)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for (dataset, model), group in results.groupby(["dataset", "model"]):
        row = {"dataset": dataset, "model": model, "runs": len(group)}
        for metric in ("test_accuracy", "test_macro_f1", "train_seconds", "inference_ms",
                       "parameters", "peak_vram_mb"):
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std()
        # Median is useful for noisy wall-clock inference timings.
        row["inference_ms_median"] = group["inference_ms"].median()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(root / "summary.csv", index=False)
    tuning_path = root / "tuning.csv"
    if tuning_path.exists():
        tuning = pd.read_csv(tuning_path)
        best_indices = tuning.groupby(["dataset", "model"])["val_macro_f1"].idxmax()
        tuning.loc[best_indices, ["dataset", "model", "val_macro_f1", "config"]].to_csv(
            root / "best_configs.csv", index=False
        )

    for metric, label, filename in [
        ("test_accuracy", "Test accuracy", "test_accuracy.png"),
        ("test_macro_f1", "Test macro-F1", "test_macro_f1.png"),
    ]:
        grouped = mean_std(results, metric)
        datasets = list(grouped["dataset"].unique())
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        x = range(len(datasets))
        width = 0.24
        for j, model in enumerate([m for m in COLORS if m in grouped["model"].unique()]):
            values = grouped[grouped.model == model].set_index("dataset").reindex(datasets)
            offsets = [v + (j - 1) * width for v in x]
            ax.bar(offsets, values["mean"], width, yerr=values["std"].fillna(0),
                   label=model, color=COLORS[model], capsize=3)
        ax.set_xticks(list(x), datasets)
        ax.set_ylabel(label)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, ncol=3)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(figures / filename, dpi=180)
        plt.close(fig)

    flickr = results[results.dataset == "Flickr"]
    if not flickr.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for model, group in flickr.groupby("model"):
            axes[0].scatter(group["parameters"], group["test_accuracy"],
                            label=model, color=COLORS.get(model), alpha=0.8)
            axes[1].scatter(group["train_seconds"], group["test_accuracy"],
                            label=model, color=COLORS.get(model), alpha=0.8)
        axes[0].set_xlabel("Trainable parameters")
        axes[1].set_xlabel("Training time (seconds)")
        for ax in axes:
            ax.set_ylabel("Test accuracy")
            ax.grid(alpha=0.2)
        axes[1].legend(frameon=False)
        fig.savefig(figures / "flickr_efficiency.png", dpi=180)
        plt.close(fig)

    robustness_path = root / "flickr_robustness.csv"
    if robustness_path.exists():
        robust = pd.read_csv(robustness_path)
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        for model, group in robust.groupby("model"):
            curve = group.groupby("edge_drop_fraction")["test_accuracy"].agg(["mean", "std"])
            ax.errorbar(curve.index, curve["mean"], yerr=curve["std"].fillna(0),
                        marker="o", capsize=3, label=model, color=COLORS.get(model))
        ax.set_xlabel("Fraction of undirected edges removed")
        ax.set_ylabel("Flickr test accuracy")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        fig.savefig(figures / "flickr_edge_robustness.png", dpi=180)
        plt.close(fig)

    print(f"Wrote summary to {root / 'summary.csv'} and figures to {figures}")


if __name__ == "__main__":
    main()
