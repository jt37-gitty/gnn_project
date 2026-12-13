# GNN Node Classification: Actor, Amazon-Ratings, and Flickr

## Project overview

This project compares three Graph Neural Network (GNN) architectures for **single-label transductive node classification**:

- Graph Convolutional Network (GCN)
- GraphSAGE
- Generalized PageRank GNN (GPR-GNN)

The models are evaluated on Actor, Amazon-Ratings, and Flickr. This gives nine model–dataset combinations. Each combination is evaluated over five runs. Two additional analyses are performed on Flickr, the largest dataset: computational efficiency and robustness to random edge removal.

The follow-up experiment adds deeper/residual and class-weighted configurations. Generated datasets, checkpoints, and result files are kept locally and are not required to clone the source code.

## Task and graph representation

The task is to predict a class label for each node in a graph. The graph is represented using:

- `data.x`: node feature matrix.
- `data.edge_index`: graph connectivity.
- `data.y`: node labels.
- `train_mask`, `val_mask`, and `test_mask`: identify nodes used for training, validation, and testing.

This is a **transductive** learning setup. The full graph structure and node features, including those of validation and test nodes, are available during training. Only training-node labels contribute to the training loss. Validation labels are used for model selection and early stopping, while test labels are held out until final evaluation.

## Datasets

| Dataset | Node meaning | Edge meaning | Nodes | `edge_index` entries | Features | Classes |
|---|---|---|---:|---:|---:|---:|
| Actor | Actors | Actors co-occurring on a Wikipedia page | 7,600 | 30,019 | 932 | 5 |
| Amazon-Ratings | Products | Frequent co-purchases | 24,492 | 186,100 | 300 | 5 |
| Flickr | Images | Shared context such as location, gallery, or tags | 89,250 | 899,756 | 500 | 7 |

`edge_index` stores both directions of an undirected relationship. The project uses **Amazon-Ratings**, not Amazon Photo.

## Models

### GCN
The model supports configurable depth. Its original two-layer form remains the default; deeper variants can use LayerNorm-based residual hidden blocks to improve optimization through stacked graph convolutions. ReLU and dropout are used for regularization.

### GraphSAGE
The model supports configurable depth and optional LayerNorm-based residual hidden blocks. This project uses **full-batch training**, not neighbor-sampled mini-batches.

### GPR-GNN
A feature MLP first transforms node attributes, optionally using deeper residual hidden blocks. A trainable generalized PageRank propagation layer then combines information from multiple graph-hop distances using learned coefficients.

The experiment also evaluates inverse-square-root class-weighted cross-entropy, which gives underrepresented training classes more influence without applying the full inverse-frequency correction.

## Repository structure

```text
gnn_project/
├── src/
│   └── gnn_project/
│       ├── data.py
│       ├── models.py
│       ├── experiment.py
│       ├── run_experiments.py
│       ├── flickr_analysis.py
│       └── make_plots.py
├── tests/
├── requirements.txt
├── README.md
└── REPORT.md
```

The `data/` and `outputs*/` directories are created locally and are excluded from Git. PyTorch Geometric downloads/processes datasets under `data/` when needed. Experiment results and checkpoints are generated under the selected output directory.

### Source code organization

- `data.py`: loads datasets, obtains official masks, checks split overlap, and computes graph metadata.
- `models.py`: defines GCN, GraphSAGE, GPR-GNN, and the model factory.
- `experiment.py`: handles random seeding, training, validation, early stopping, tuning, metrics, inference timing, and result records.
- `run_experiments.py`: runs model–dataset combinations and saves tuning results, final results, selected configurations, and checkpoints.
- `flickr_analysis.py`: evaluates trained Flickr checkpoints after random edge removal.
- `make_plots.py`: aggregates result tables and generates figures; it does not train models.

## Dependencies

The project requires Python and the following packages:

| Package | Minimum version |
|---|---:|
| PyTorch | 2.2 |
| PyTorch Geometric | 2.5 |
| scikit-learn | 1.3 |
| NumPy | 1.24 |
| Matplotlib | 3.7 |
| pandas | 2.0 |

These are minimum versions, not an exact environment snapshot. Installation may differ depending on the operating system and whether CPU or CUDA is used. For PyTorch and PyTorch Geometric, follow their official installation instructions to select compatible builds.

## Setup (macOS)

Open Terminal and go to the project root:

```zsh
cd "$HOME/Downloads/gnn_project_Final 2"
```

Python 3.11 or newer is recommended. Create and activate a virtual environment:

```zsh
python3 -m venv .venv
source .venv/bin/activate
```

Install the requirements:

```zsh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set the source path for the current Terminal session and verify the installation:

```zsh
export PYTHONPATH="$PWD/src"
python -c "import torch, torch_geometric; print(torch.__version__, torch_geometric.__version__)"
```

The experiment runner uses CUDA when available and otherwise runs on CPU. On macOS, it defaults to CPU.

## Training and evaluation protocol

The full experiment uses:

- Optimizer: Adam.
- Loss: cross-entropy.
- Maximum epochs: 100.
- Early-stopping patience: 15 epochs.
- Hyperparameter and checkpoint selection metric: validation macro-F1.
- Candidate configurations: six per model–dataset pair, including the original three, 3-/4-layer residual variants, and a class-weighted variant.
- Tuning records: 54 across nine model–dataset pairs.
- Final runs: 45 (3 models × 3 datasets × 5 runs).

Actor and Amazon-Ratings use five official split columns. Flickr has one official split, reused with five different model initializations.

Training loss is calculated only on nodes selected by `train_mask`. Validation macro-F1 is evaluated during training and selects the best checkpoint and controls early stopping. After restoring the best validation checkpoint, accuracy and macro-F1 are calculated on `test_mask`.

The selected configuration is the best among the six tested candidates; it is not guaranteed to be a global optimum. The tuning candidates are evaluated on official split 0, and the selected configuration is then evaluated across the five final runs.

## Running the project

Run commands from the project root with the virtual environment activated.

### 1. Mini-run / smoke test

A mini-run checks that the data-loading, model, training, and output-saving pipeline works. It uses a reduced experiment and is **not a final performance evaluation**.

```zsh
export PYTHONPATH="$PWD/src"
python -m gnn_project.run_experiments --models GCN --datasets Actor --seeds 0 --epochs 1 --patience 1 --skip-tuning --output-root outputs_check
```

The mini-run output is for pipeline verification only. Do not mix its results with the full experiment.

### 2. Full experiment

The full run performs hyperparameter candidate evaluation and the final five-run experiment for all model–dataset combinations.

```zsh
export PYTHONPATH="$PWD/src"
python -m gnn_project.run_experiments --output-root outputs_improved
```

Add `--clean-output` only when you intend to clear generated results in the selected output directory.

### 3. Flickr robustness analysis

After the enhanced experiment has generated the trained Flickr checkpoints, run:

```zsh
export PYTHONPATH="$PWD/src"
python -m gnn_project.flickr_analysis --output-root outputs_improved --overwrite
```

This evaluates saved Flickr checkpoints after random edge removal, without retraining the models.

### 4. Generate plots and summaries

After the experiment and robustness analysis:

```zsh
export PYTHONPATH="$PWD/src"
python -m gnn_project.make_plots --output-root outputs_improved
```

This aggregates result tables and generates figures. It does not train the models.

A complete run may take several hours depending on the computer. Keep the machine connected to power and prevent it from sleeping during execution. Do not start another run in the same output directory while an experiment is running.

## Final output files

The experiment writes generated files to the selected output directory (here, `outputs_improved/`):

| Artifact | Description |
|---|---|
| `results.csv` | Final test results for all 45 runs |
| `tuning.csv` | Hyperparameter-candidate evaluation records (54 rows) |
| `best_configs.csv` | Selected configuration for each of the nine model–dataset pairs |
| `summary.csv` | Aggregate means, standard deviations, and median inference latency (9 rows) |
| `dataset_summary.jsonl` | Dataset statistics and split information |
| `flickr_robustness.csv` | Flickr edge-removal evaluation results (90 rows) |
| `checkpoints/` | Trained model checkpoints |
| `figures/test_accuracy.png` | Accuracy comparison |
| `figures/test_macro_f1.png` | Macro-F1 comparison |
| `figures/flickr_efficiency.png` | Flickr efficiency comparison |
| `figures/flickr_edge_robustness.png` | Flickr robustness comparison |

Generated output directories are local artifacts and are excluded from the GitHub source repository.

## Additional analyses on Flickr

### Computational efficiency

The efficiency analysis records training-loop time, full-graph inference latency, and the number of trainable model parameters.

Training-loop time includes validation, so it is not a measurement of training-only computation. Runtime measurements depend on the hardware and implementation. The reported experiments used CPU execution; GPU performance was not evaluated.

### Robustness to edge removal

The robustness analysis evaluates trained Flickr checkpoints at 0%, 10%, 20%, 30%, 40%, and 50% edge removal, without retraining.

Each removal percentage is independently sampled; the conditions are not a nested progressive sequence. Both directions of an undirected edge are removed together, and self-loops are preserved. For a given seed and removal percentage, the same corruption pattern is used across the three models.

## Interpretation and limitations

- The best-performing architecture differs by dataset; there is no universal winner.
- The hyperparameter search tests only six candidate configurations per model–dataset pair, so it does not establish a global optimum.
- Hyperparameter selection uses validation macro-F1 on official split 0.
- Flickr has one official split. Its five runs measure initialization variation, not variation across five independent data splits.
- GraphSAGE is evaluated using full-batch training; neighbor-sampled GraphSAGE is not benchmarked.
- Runtime measurements depend on the hardware and implementation. CPU measurements do not establish GPU efficiency.
- Accuracy and macro-F1 provide complementary views of performance. A gap between them can indicate that performance differs across classes; per-class precision, recall, F1, and confusion matrices can provide further detail.

## References

- Pei et al., *Geom-GCN*: https://arxiv.org/abs/2002.05287
- Zeng et al., *GraphSAINT*: https://arxiv.org/abs/1907.04931
- *GPR-GNN*: https://arxiv.org/abs/2006.07988
- Platonov et al., heterophily evaluation: https://arxiv.org/abs/2302.11640
- PyTorch Geometric dataset documentation: https://pytorch-geometric.readthedocs.io/en/latest/modules/datasets.html
