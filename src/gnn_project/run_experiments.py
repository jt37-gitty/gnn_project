"""Run tuning and the full 3-model x 3-dataset comparison."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch

from .data import dataset_summary, load_dataset
from .experiment import DEFAULT_CONFIGS, fit_one, measure_inference_ms, save_record, tune_one
from .models import MODEL_REGISTRY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data", help="Directory containing PyG datasets")
    parser.add_argument("--output-root", default="outputs", help="Directory for results/checkpoints")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-tuning", action="store_true", help="Use the first default configuration")
    parser.add_argument("--clean-output", action="store_true",
                        help="Delete generated results/checkpoints/figures before a fresh full run; data is preserved")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_REGISTRY), default=list(MODEL_REGISTRY))
    parser.add_argument("--datasets", nargs="+", choices=["Actor", "Amazon-Ratings", "Flickr"],
                        default=["Actor", "Amazon-Ratings", "Flickr"])
    return parser.parse_args()


def upsert_best_config(path: Path, row: dict) -> None:
    """Keep one selected configuration per dataset/model pair."""
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    keyed = {(r["dataset"], r["model"]): r for r in existing}
    keyed[(row["dataset"], row["model"])] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "model", "val_macro_f1", "config"])
        writer.writeheader()
        writer.writerows(keyed.values())


def clean_generated_outputs(out: Path) -> None:
    """Remove generated artifacts only; never delete downloaded datasets."""
    for name in ("results.csv", "tuning.csv", "best_configs.csv", "summary.csv",
                 "dataset_summary.jsonl", "flickr_robustness.csv"):
        target = out / name
        if target.exists():
            target.unlink()
    for name in ("checkpoints", "figures"):
        target = out / name
        if target.exists():
            shutil.rmtree(target)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)
    if args.clean_output:
        clean_generated_outputs(out)

    summary_path = out / "dataset_summary.jsonl"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        for name in args.datasets:
            bundle = load_dataset(name, args.data_root)
            summary = dataset_summary(bundle)
            summary_file.write(json.dumps(summary) + "\n")
            print(
                f"\n{bundle.name}: {summary['nodes']} nodes, "
                f"{summary['unique_undirected_pairs']} unique undirected pairs, "
                f"{summary['features']} features, {summary['classes']} classes"
            )

            for model_name in args.models:
                if args.skip_tuning:
                    config = DEFAULT_CONFIGS[0]
                    trials = []
                    selected_val = float("nan")
                else:
                    config, trials = tune_one(
                        bundle, model_name, DEFAULT_CONFIGS, device,
                        args.epochs, args.patience
                    )
                    selected_val = max(t["val_macro_f1"] for t in trials)
                if trials:
                    tuning_path = out / "tuning.csv"
                    for trial in trials:
                        save_record(trial, tuning_path)

                upsert_best_config(out / "best_configs.csv", {
                    "dataset": bundle.name,
                    "model": model_name,
                    "val_macro_f1": selected_val,
                    "config": json.dumps(config.__dict__, sort_keys=True),
                })
                print(f"  {model_name}: selected {config}")

                train_mask = bundle.data.train_mask
                split_count = train_mask.size(1) if train_mask.ndim == 2 else 1
                for seed in seeds:
                    split_index = seed % split_count
                    record, model = fit_one(
                        bundle, model_name, config, seed, split_index,
                        device, args.epochs, args.patience, evaluate_test=True
                    )
                    record["inference_ms"] = measure_inference_ms(model, bundle, device)
                    save_record(record, out / "results.csv")
                    checkpoint_dir = out / "checkpoints" / bundle.name / model_name
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        "state_dict": model.cpu().state_dict(),
                        "model": model_name,
                        "dataset": bundle.name,
                        "seed": seed,
                        "split_index": split_index,
                        "config": config.__dict__,
                    }, checkpoint_dir / f"seed_{seed}.pt")
                    print(
                        f"    seed={seed} split={split_index} "
                        f"test_acc={record['test_accuracy']:.4f} "
                        f"macro_f1={record['test_macro_f1']:.4f} "
                        f"train_s={record['train_seconds']:.1f}"
                    )


if __name__ == "__main__":
    main()
