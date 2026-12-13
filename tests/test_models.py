import torch
import pytest
from torch_geometric.data import Data

from gnn_project.data import DatasetBundle
from gnn_project.experiment import Config, fit_one
from gnn_project.models import build_model


@pytest.mark.parametrize("name", ["GCN", "GraphSAGE", "GPR-GNN"])
@pytest.mark.parametrize("residual", [False, True])
def test_deeper_models_preserve_output_shape_and_backpropagate(name, residual):
    torch.manual_seed(7)
    x = torch.randn(8, 5)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 0],
         [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 0, 7]]
    )
    model = build_model(
        name, in_channels=5, hidden_channels=8, out_channels=3, dropout=0.0,
        num_layers=4, residual=residual,
    )
    output = model(x, edge_index)
    assert output.shape == (8, 3)
    output.square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_class_weighted_residual_training_runs_on_official_masks():
    torch.manual_seed(11)
    data = Data(
        x=torch.randn(12, 4),
        edge_index=torch.tensor(
            [[0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11],
             [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9, 11, 10]]
        ),
        y=torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 0, 1, 2, 0]),
        train_mask=torch.tensor([1] * 6 + [0] * 6, dtype=torch.bool),
        val_mask=torch.tensor([0] * 6 + [1] * 3 + [0] * 3, dtype=torch.bool),
        test_mask=torch.tensor([0] * 9 + [1] * 3, dtype=torch.bool),
    )
    bundle = DatasetBundle("synthetic", data, num_features=4, num_classes=3)
    record, _ = fit_one(
        bundle, "GCN",
        Config(hidden_channels=8, dropout=0.0, num_layers=3, residual=True,
               class_weighting=True),
        seed=3, split_index=0, device=torch.device("cpu"),
        max_epochs=2, patience=1,
    )
    assert record["best_epoch"] > 0
    assert torch.isfinite(torch.tensor(record["test_macro_f1"]))


def test_two_layer_default_keeps_legacy_parameter_keys():
    model = build_model("GCN", 5, 8, 3, 0.0)
    assert {"conv1.lin.weight", "conv2.lin.weight"} <= set(model.state_dict())
