"""Dataset loading and official split handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Actor, Flickr, HeterophilousGraphDataset
from torch_geometric.utils import homophily


@dataclass
class DatasetBundle:
    name: str
    data: Data
    num_features: int
    num_classes: int


def load_dataset(name: str, root: str | Path) -> DatasetBundle:
    """Load one of the three project datasets from PyTorch Geometric."""
    root = str(root)
    normalized = name.lower().replace("_", "-")
    if normalized == "actor":
        dataset = Actor(root=str(Path(root) / "Actor"))
    elif normalized in {"amazon", "amazon-ratings", "amazonratings"}:
        dataset = HeterophilousGraphDataset(
            root=str(Path(root) / "AmazonRatings"), name="Amazon-ratings"
        )
        normalized = "amazon-ratings"
    elif normalized == "flickr":
        dataset = Flickr(root=str(Path(root) / "Flickr"))
    else:
        raise ValueError(f"Unknown dataset {name!r}; choose Actor, Amazon-Ratings, or Flickr.")

    data = dataset[0]
    if data.y.ndim != 1:
        raise ValueError(f"Expected single-label node classification labels for {name}.")
    if int(data.y.min()) < 0:
        raise ValueError(f"Dataset {name} contains negative labels; check its preprocessing.")
    canonical = {"amazon-ratings": "Amazon-Ratings", "actor": "Actor", "flickr": "Flickr"}[normalized]
    return DatasetBundle(
        canonical,
        data,
        int(dataset.num_features),
        int(data.y.max().item()) + 1,
    )


def mask_for_split(mask: torch.Tensor, split_index: int = 0) -> torch.Tensor:
    """Select a documented mask column when a dataset provides multiple splits."""
    if mask.ndim == 1:
        return mask.bool()
    if mask.ndim != 2:
        raise ValueError(f"Expected a 1D or 2D mask, got shape {tuple(mask.shape)}")
    if split_index >= mask.shape[1]:
        raise IndexError(f"Split {split_index} requested, but mask has {mask.shape[1]} splits")
    return mask[:, split_index].bool()


def get_split(data: Data, split_index: int = 0) -> tuple[torch.Tensor, ...]:
    """Return train/validation/test masks; never silently invent a test split."""
    required = ("train_mask", "val_mask", "test_mask")
    missing = [key for key in required if getattr(data, key, None) is None]
    if missing:
        raise ValueError(f"Dataset is missing official masks: {', '.join(missing)}")
    masks = tuple(mask_for_split(getattr(data, key), split_index) for key in required)
    train, val, test = masks
    if any(mask.numel() != data.num_nodes for mask in masks):
        raise ValueError("A split mask length does not match the node count")
    if (train & val).any() or (train & test).any() or (val & test).any():
        raise ValueError("Train, validation, and test masks overlap")
    if not all(mask.any() for mask in masks):
        raise ValueError("A split mask is empty")
    return masks


def dataset_summary(bundle: DatasetBundle) -> dict[str, float | int | str]:
    data = bundle.data
    edge_homophily = float(homophily(data.edge_index, data.y))
    endpoints = data.edge_index
    undirected_pairs = torch.stack(
        (torch.minimum(endpoints[0], endpoints[1]),
         torch.maximum(endpoints[0], endpoints[1])), dim=1
    )
    return {
        "dataset": bundle.name,
        "nodes": int(data.num_nodes),
        "edge_index_entries": int(data.edge_index.size(1)),
        "unique_undirected_pairs": int(torch.unique(undirected_pairs, dim=0).size(0)),
        "features": bundle.num_features,
        "classes": bundle.num_classes,
        "edge_homophily": edge_homophily,
        "train_nodes": int(mask_for_split(data.train_mask).sum()),
        "validation_nodes": int(mask_for_split(data.val_mask).sum()),
        "test_nodes": int(mask_for_split(data.test_mask).sum()),
    }
