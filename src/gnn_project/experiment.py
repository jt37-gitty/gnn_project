"""Training, validation-based tuning, and repeated evaluation."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from .data import DatasetBundle, get_split
from .models import build_model


@dataclass(frozen=True)
class Config:
    hidden_channels: int = 64
    dropout: float = 0.5
    learning_rate: float = 0.01
    weight_decay: float = 0.0005
    gpr_hops: int = 10
    gpr_alpha: float = 0.1
    num_layers: int = 2
    residual: bool = False
    class_weighting: bool = False


DEFAULT_CONFIGS = [
    Config(64, 0.5, 0.01, 0.0005, 10, 0.1),
    Config(64, 0.3, 0.005, 0.005, 5, 0.2),
    Config(128, 0.5, 0.01, 0.0005, 10, 0.1),
    Config(64, 0.5, 0.01, 0.0005, 10, 0.1, num_layers=3, residual=True),
    Config(64, 0.5, 0.01, 0.0005, 10, 0.1, num_layers=4, residual=True),
    Config(64, 0.5, 0.01, 0.0005, 10, 0.1, class_weighting=True),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prediction_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    pred = logits.argmax(dim=-1).detach().cpu().numpy()
    truth = labels.detach().cpu().numpy()
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
    }


def fit_one(
    bundle: DatasetBundle,
    model_name: str,
    config: Config,
    seed: int,
    split_index: int,
    device: torch.device,
    max_epochs: int = 300,
    patience: int = 50,
    evaluate_test: bool = True,
) -> tuple[dict, torch.nn.Module]:
    seed_everything(seed)
    train_mask, val_mask, test_mask = get_split(bundle.data, split_index)
    data = bundle.data.to(device)
    train_mask, val_mask, test_mask = train_mask.to(device), val_mask.to(device), test_mask.to(device)
    model = build_model(model_name, bundle.num_features, config.hidden_channels,
                        bundle.num_classes, config.dropout, config.gpr_hops, config.gpr_alpha,
                        config.num_layers, config.residual).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    class_weights = None
    if config.class_weighting:
        class_counts = torch.bincount(
            data.y[train_mask], minlength=bundle.num_classes
        ).to(dtype=torch.float)
        class_weights = class_counts.clamp_min(1).rsqrt()
        class_weights /= class_weights.mean()
    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(
            logits[train_mask], data.y[train_mask], weight=class_weights
        )
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(data.x, data.edge_index)
            val_metrics = prediction_metrics(val_logits[val_mask], data.y[val_mask])
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    if evaluate_test:
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            test_metrics = prediction_metrics(logits[test_mask], data.y[test_mask])
        test_accuracy = test_metrics["accuracy"]
        test_macro_f1 = test_metrics["macro_f1"]
    else:
        # During tuning, use validation only. Do not read test labels or report test metrics.
        test_accuracy = float("nan")
        test_macro_f1 = float("nan")
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    if device.type == "cuda" else float("nan"))
    record = {
        "dataset": bundle.name,
        "model": model_name,
        "seed": seed,
        "split_index": split_index,
        "best_epoch": best_epoch,
        "val_macro_f1": best_val_f1,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "train_seconds": train_seconds,
        "inference_ms": float("nan"),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_vram_mb": peak_vram_mb,
        "config": json.dumps(asdict(config), sort_keys=True),
    }
    return record, model


def tune_one(
    bundle: DatasetBundle,
    model_name: str,
    configs: list[Config],
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[Config, list[dict]]:
    """Select hyperparameters using validation macro-F1 on official split zero."""
    results = []
    for trial, config in enumerate(configs):
        record, _ = fit_one(bundle, model_name, config, seed=20_000 + trial,
                            split_index=0, device=device,
                            max_epochs=max_epochs, patience=patience,
                            evaluate_test=False)
        results.append(record)
    best = max(range(len(results)), key=lambda i: results[i]["val_macro_f1"])
    return configs[best], results


def measure_inference_ms(model: torch.nn.Module, bundle: DatasetBundle,
                         device: torch.device, repeats: int = 20) -> float:
    data = bundle.data.to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(3):
            model(data.x, data.edge_index)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(data.x, data.edge_index)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / repeats


def save_record(record: dict, csv_path: Path) -> None:
    import csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)
