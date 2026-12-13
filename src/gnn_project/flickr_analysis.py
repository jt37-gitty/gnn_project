"""Flickr follow-up analyses: efficiency and edge-removal robustness."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from .data import get_split, load_dataset
from .experiment import Config, prediction_metrics
from .models import build_model


def undirected_edge_dropout(edge_index: torch.Tensor, probability: float,
                            seed: int) -> torch.Tensor:
    """Independently sample an edge-removal level; drop both directions of each pair and preserve self-loops."""
    if probability <= 0:
        return edge_index
    src, dst = edge_index
    lo, hi = torch.minimum(src, dst), torch.maximum(src, dst)
    pairs = torch.stack((lo, hi), dim=1)
    unique_pairs, inverse = torch.unique(pairs, dim=0, return_inverse=True)
    generator = torch.Generator(device=edge_index.device).manual_seed(seed)
    keep_pair = torch.rand(unique_pairs.size(0), generator=generator,
                           device=edge_index.device) >= probability
    keep = keep_pair[inverse]
    keep |= src == dst
    return edge_index[:, keep]


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", default="0,1,2,3,4",
                        help="Comma-separated Flickr checkpoint seeds to analyze")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the existing flickr_robustness.csv instead of appending")
    args = parser.parse_args()
    device = torch.device(args.device)
    bundle = load_dataset("Flickr", args.data_root)
    data = bundle.data.to(device)
    _, _, test_mask = get_split(bundle.data, 0)
    test_mask = test_mask.to(device)
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    robustness_path = output / "flickr_robustness.csv"
    if args.overwrite and robustness_path.exists():
        robustness_path.unlink()
    levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]

    for seed in seeds:
        for model_name in ("GCN", "GraphSAGE", "GPR-GNN"):
            checkpoint = output / "checkpoints" / "Flickr" / model_name / f"seed_{seed}.pt"
            saved = torch.load(checkpoint, map_location=device, weights_only=False)
            config = Config(**saved["config"])
            model = build_model(model_name, bundle.num_features, config.hidden_channels,
                                bundle.num_classes, config.dropout, config.gpr_hops,
                                config.gpr_alpha, config.num_layers,
                                config.residual).to(device)
            model.load_state_dict(saved["state_dict"])
            model.eval()
            with torch.no_grad():
                for probability in levels:
                    corrupted = undirected_edge_dropout(
                        data.edge_index, probability,
                        seed=seed + int(probability * 1000),
                    )
                    start = time.perf_counter()
                    logits = model(data.x, corrupted)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    metrics = prediction_metrics(logits[test_mask], data.y[test_mask])
                    append_csv(robustness_path, {
                        "dataset": "Flickr", "model": model_name, "seed": seed,
                        "edge_drop_fraction": probability,
                        "test_accuracy": metrics["accuracy"],
                        "test_macro_f1": metrics["macro_f1"],
                        "inference_ms": elapsed_ms,
                        "remaining_edges": int(corrupted.size(1)),
                    })
                    print(f"{model_name:9s} drop={probability:.1f} "
                          f"acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
