# GNN Empirical Comparison: Actor, Amazon-Ratings, and Flickr

Sections 1–11 document the original three-candidate baseline in `outputs_final/`. The follow-up experiment in Section 12 reports the deeper/residual and class-weighted extensions saved separately in `outputs_improved/`.

## 1. Executive Summary

This project compares three Graph Neural Network architectures—GCN, GraphSAGE, and GPR-GNN—on three node-classification datasets: Actor, Amazon-Ratings, and Flickr.

The experiments evaluate all nine model–dataset combinations. Three candidate hyperparameter configurations are tested for each combination, and the selected configuration is evaluated over five runs. Performance is measured using test accuracy and macro-F1. The project also investigates computational efficiency and robustness to random edge removal on Flickr, the largest dataset.

The fresh experiment results show that the best-performing architecture varies across datasets:

- **Actor:** GPR-GNN achieves the highest mean accuracy (34.25%) and macro-F1 (32.15%).
- **Amazon-Ratings:** GraphSAGE achieves the highest mean accuracy (42.64%) and macro-F1 (23.38%).
- **Flickr:** GCN achieves the highest mean accuracy (48.02%) and macro-F1 (17.08%).

On Flickr, GPR-GNN has the lowest measured mean training-loop time (47.77 seconds) and median inference latency (153.61 ms) among the three selected implementations. GCN achieves the strongest classification scores.

In the Flickr random edge-removal experiment, GPR-GNN has the smallest mean accuracy decrease between 0% and 50% edge removal (approximately 0.54 percentage points). GCN nevertheless retains the highest absolute accuracy at every tested removal level.

Overall, no architecture is best on every dataset and evaluation dimension. Predictive performance, runtime, and sensitivity to graph perturbation should be considered together.

## 2. Task and Datasets

### 2.1 Task Definition

The task is **single-label node classification**.

Each graph contains:
- Nodes representing individual entities.
- Edges representing relationships between entities.
- Node features describing individual entities.
- Labels representing the categories to be predicted.

The objective is to predict the class of each node by learning from its features and graph relationships.

This is a **transductive node-classification setting**. During training, the complete graph structure and node feature matrix are available, but the loss is computed only using training-node labels. Validation labels are used for model selection and early stopping, while test labels are reserved for final evaluation.

### 2.2 Dataset Statistics

| Dataset | Nodes | PyG edge-index entries | Unique undirected pairs | Features | Classes | Edge homophily |
|---|---:|---:|---:|---:|---:|---:|
| Actor | 7,600 | 30,019 | 26,752 | 932 | 5 | 0.219 |
| Amazon-Ratings | 24,492 | 186,100 | 93,050 | 300 | 5 | 0.380 |
| Flickr | 89,250 | 899,756 | 449,878 | 500 | 7 | 0.319 |

The `edge_index` count represents directed entries stored by PyTorch Geometric. Unique undirected pairs are obtained by canonicalizing the endpoints of each pair. The edge homophily values and graph statistics are taken from the generated dataset summary.

Flickr is the largest dataset by both node count and edge-index entries.

### 2.3 Dataset Descriptions

**Actor**

- Nodes represent actors.
- Edges indicate co-occurrence on a Wikipedia page.
- Features are Wikipedia keyword representations.
- Labels represent five categories.
- Its relatively low edge homophily makes it a useful heterophily benchmark.

**Amazon-Ratings**

- Nodes represent products.
- Edges represent frequent co-purchases.
- Features are 300-dimensional product description embeddings.
- Labels discretize average product ratings into five classes.

**Flickr**

- Nodes represent images.
- Edges connect images related through shared properties such as location, gallery, or tags.
- Features are 500-dimensional image description vectors.
- Labels represent seven classes.

The Amazon-Ratings dataset is used throughout this project. Amazon Photo was considered initially but is not part of the final experiments.

### 2.4 Class Imbalance and Metrics

The datasets include multiple classes, and the gap between accuracy and macro-F1 in the results indicates that aggregate accuracy alone does not describe performance evenly across classes.

Accuracy is the proportion of test nodes classified correctly. Macro-F1 is the unweighted average of the F1 score calculated separately for each class. Reporting both metrics gives a broader view, particularly when class frequencies differ.

## 3. Models

Three GNN architectures were selected.

| Model | Role | Implementation |
|---|---|---|
| GCN | Standard message-passing baseline | Two `GCNConv` layers |
| GraphSAGE | Neighborhood aggregation architecture | Two `SAGEConv` layers |
| GPR-GNN | Generalized PageRank-based propagation | Two-layer feature MLP followed by trainable multi-hop propagation |

### 3.1 GCN

Graph Convolutional Network aggregates information from neighboring nodes using normalized graph convolution. The implementation contains two `GCNConv` layers with ReLU activation and dropout.

### 3.2 GraphSAGE

GraphSAGE learns node representations through neighborhood aggregation. The implementation contains two `SAGEConv` layers. It uses full-batch training on the complete graph rather than neighbor-sampled training.

### 3.3 GPR-GNN

GPR-GNN combines feature transformation with generalized PageRank propagation. The implementation first transforms node features using a two-layer MLP and then applies trainable multi-hop propagation coefficients. The coefficients use a PPR-style initialization.

## 4. Experimental Protocol

### 4.1 Environment

The experiment was run using CPU-based PyTorch. The project environment recorded for the experiment was:

| Component | Version |
|---|---|
| Python | 3.13.7 |
| PyTorch | 2.15.0+cpu |
| PyTorch Geometric | 2.8.1 |
| NumPy | 2.5.5 |
| Pandas | 3.1.1 |
| Scikit-learn | 1.9.1 |
| Matplotlib | 3.11.2 |

The experiment result records contain no CUDA peak-memory measurements; the `peak_vram_mb` values are unavailable because the runs used CPU.

### 4.2 Hyperparameter Tuning

Three predeclared candidate configurations were evaluated for each model–dataset pair, producing 27 tuning records.

The tuning process selected the configuration with the highest validation macro-F1 on official split 0. Test metrics were not used to select configurations.

The candidate configurations were:

| Configuration | Hidden channels | Dropout | Learning rate | Weight decay | GPR hops | GPR alpha |
|---|---:|---:|---:|---:|---:|---:|
| A | 64 | 0.5 | 0.01 | 0.0005 | 10 | 0.1 |
| B | 64 | 0.3 | 0.005 | 0.005 | 5 | 0.2 |
| C | 128 | 0.5 | 0.01 | 0.0005 | 10 | 0.1 |

For GCN and GraphSAGE, the GPR-specific fields are not applicable to the model architecture; they are retained in the common configuration record.

The selected configurations, verified against `best_configs.csv`, were:

| Dataset | GCN | GraphSAGE | GPR-GNN |
|---|---|---|---|
| Actor | C | A | C |
| Amazon-Ratings | C | A | C |
| Flickr | C | B | B |

The search is a limited three-configuration comparison, not an exhaustive hyperparameter optimization.

### 4.3 Final Evaluation

The selected configuration for each model–dataset pair was evaluated over five runs.

- Actor uses official split columns 0–4.
- Amazon-Ratings uses official split columns 0–4.
- Flickr uses its single official split across five different model initializations.

The training setup uses:
- Adam optimizer.
- Cross-entropy loss.
- Maximum 100 epochs.
- Early stopping patience of 15 epochs.
- Validation macro-F1 for checkpoint selection and early stopping.

The final experiment therefore contains nine model–dataset combinations and 45 final evaluation runs.

### 4.4 Evaluation Metrics

The experiment records:
- Test accuracy.
- Test macro-F1.
- Training-loop time.
- Full-graph inference latency.
- Trainable parameter count.
- Peak GPU memory, when CUDA is available.

Training-loop time includes the training and validation operations performed during the epoch loop. It should not be interpreted as pure training-only computation. Inference latency is measured for full-graph inference. Runtime measurements depend on the hardware and software environment.

## 5. Main Results

The following values are **mean ± sample standard deviation over five runs**. Accuracy and macro-F1 are expressed as percentages. Values are calculated from the fresh `summary.csv`.

| Dataset | Model | Test accuracy (%) | Test macro-F1 (%) |
|---|---|---:|---:|
| Actor | GCN | 28.47 ± 0.54 | 24.17 ± 0.71 |
| Actor | GraphSAGE | 33.41 ± 0.86 | 31.04 ± 1.90 |
| Actor | **GPR-GNN** | **34.25 ± 1.03** | **32.15 ± 0.77** |
| Amazon-Ratings | GCN | 42.07 ± 0.59 | 21.75 ± 0.61 |
| Amazon-Ratings | **GraphSAGE** | **42.64 ± 0.37** | **23.38 ± 0.59** |
| Amazon-Ratings | GPR-GNN | 40.59 ± 3.24 | 22.65 ± 4.41 |
| Flickr | **GCN** | **48.02 ± 1.49** | **17.08 ± 1.94** |
| Flickr | GraphSAGE | 41.26 ± 7.48 | 14.26 ± 3.76 |
| Flickr | GPR-GNN | 45.89 ± 1.82 | 15.33 ± 1.91 |

### 5.1 Results Interpretation

**Actor**

GPR-GNN performs best on both accuracy and macro-F1, achieving 34.25% accuracy and 32.15% macro-F1. GraphSAGE is also competitive, while GCN obtains the lowest scores among the three architectures. The result is consistent with the possibility that multi-hop propagation is useful for this graph, although the experiment does not isolate the cause of the performance difference.

**Amazon-Ratings**

GraphSAGE achieves the highest mean accuracy and macro-F1, at 42.64% and 23.38%, respectively. GCN obtains a similar accuracy but a lower macro-F1. GPR-GNN has larger run-to-run variation than the other two models, particularly in macro-F1 (standard deviation 4.41 percentage points).

**Flickr**

GCN achieves the highest mean accuracy and macro-F1, at 48.02% and 17.08%, respectively. GraphSAGE has the largest run-to-run variation, with an accuracy standard deviation of 7.48 percentage points. All three models have notably lower macro-F1 than accuracy, indicating that aggregate accuracy does not reflect equal performance across all seven classes.

### 5.2 Overall Comparison

No architecture consistently outperforms the others across all three datasets:

- GPR-GNN performs best on Actor.
- GraphSAGE performs best on Amazon-Ratings.
- GCN performs best on Flickr.

Model performance should therefore be interpreted within each dataset rather than by directly ranking raw accuracy values across different datasets.

## 6. Efficiency Analysis

Efficiency was evaluated using training-loop time, inference latency, and trainable parameter count. The following table reports the mean training-loop time and the median of the five run-level inference measurements. Parameter counts are constant across the five runs for each selected model–dataset configuration.

### 6.1 Efficiency Results

| Dataset | Model | Mean training-loop time (s) | Median inference latency (ms) | Trainable parameters |
|---|---|---:|---:|---:|
| Actor | GCN | 12.40 | 19.05 | 120,069 |
| Actor | GraphSAGE | 23.04 | 79.59 | 120,005 |
| Actor | GPR-GNN | 23.08 | 25.82 | 120,080 |
| Amazon-Ratings | GCN | 84.42 | 64.43 | 39,173 |
| Amazon-Ratings | GraphSAGE | 76.21 | 159.52 | 39,109 |
| Amazon-Ratings | GPR-GNN | 63.60 | 208.19 | 39,184 |
| Flickr | GCN | 172.93 | 375.94 | 65,031 |
| Flickr | GraphSAGE | 96.85 | 600.13 | 64,967 |
| Flickr | GPR-GNN | 47.77 | 153.61 | 32,525 |

### 6.2 Efficiency Interpretation

On Flickr:

- GPR-GNN has the lowest measured mean training-loop time at 47.77 seconds.
- GPR-GNN also has the lowest median inference latency at 153.61 ms.
- GCN has the highest classification accuracy and macro-F1.
- GraphSAGE has the highest median inference latency at 600.13 ms.
- The selected GPR-GNN configuration has 32,525 trainable parameters, approximately half the parameter count of the selected GCN and GraphSAGE configurations.

These results demonstrate a trade-off between predictive performance and computational cost in the tested implementations. They are specific to the CPU hardware and software environment used and should not be generalized as GPU efficiency comparisons.

## 7. Flickr Edge-Removal Robustness

### 7.1 Objective

The robustness experiment evaluates how sensitive the three trained models are to random removal of graph edges. Flickr is used because it is the largest dataset in the project.

Each saved model checkpoint is evaluated under six edge-removal conditions: 0%, 10%, 20%, 30%, 40%, and 50%.

The experiment evaluates three models across five checkpoints and six conditions, producing 90 evaluations.

### 7.2 Methodology

The edge-removal procedure:
- Treats the graph as undirected.
- Removes both directions of an undirected edge pair together.
- Preserves self-loops.
- Uses deterministic random sampling for each seed and removal percentage.
- Applies the same corruption pattern across all three models for a given seed and removal percentage.
- Keeps trained model parameters fixed; models are not retrained after graph corruption.

The removal conditions are independently sampled. They are not nested progressive-removal levels.

### 7.3 Robustness Results

The following values are mean test accuracy and macro-F1 over five checkpoints, expressed as percentages. They are recalculated from the fresh `flickr_robustness.csv`.

**Test accuracy (%)**

| Edges removed | GCN | GraphSAGE | GPR-GNN |
|---:|---:|---:|---:|
| 0% | 48.02 | 41.26 | 45.89 |
| 10% | 47.86 | 41.11 | 45.82 |
| 20% | 47.51 | 40.91 | 45.67 |
| 30% | 47.12 | 40.75 | 45.67 |
| 40% | 46.63 | 40.61 | 45.53 |
| 50% | 45.95 | 40.06 | 45.35 |

**Test macro-F1 (%)**

| Edges removed | GCN | GraphSAGE | GPR-GNN |
|---:|---:|---:|---:|
| 0% | 17.08 | 14.26 | 15.33 |
| 10% | 17.09 | 14.24 | 15.34 |
| 20% | 16.98 | 14.23 | 15.36 |
| 30% | 16.91 | 14.18 | 15.40 |
| 40% | 16.78 | 14.33 | 15.42 |
| 50% | 16.62 | 14.32 | 15.44 |

### 7.4 Robustness Interpretation

At 50% edge removal, the mean accuracy changes relative to the 0% condition are:

| Model | Accuracy at 0% | Accuracy at 50% | Accuracy reduction |
|---|---:|---:|---:|
| GCN | 48.02% | 45.95% | 2.07 percentage points |
| GraphSAGE | 41.26% | 40.06% | 1.19 percentage points |
| GPR-GNN | 45.89% | 45.35% | 0.54 percentage points |

GPR-GNN exhibits the smallest mean accuracy reduction under random edge removal. GCN remains the most accurate model at every removal level, although its absolute accuracy decreases more than that of GPR-GNN.

Macro-F1 changes relatively little across the tested conditions. The mean macro-F1 of GPR-GNN increases slightly from 15.33% at 0% removal to 15.44% at 50% removal. GraphSAGE also shows a small increase between those endpoints, while GCN's mean macro-F1 decreases from 17.08% to 16.62%.

These observations suggest that the models respond differently to graph connectivity changes. GPR-GNN is less sensitive in terms of mean accuracy reduction, whereas GCN maintains the strongest absolute classification performance. Since each removal percentage is independently sampled, the table should not be interpreted as a single graph being progressively damaged.

## 8. Limitations and Future Improvements

1. **Limited hyperparameter search:** Only three configurations were tested per model–dataset pair. A larger search could identify better-performing configurations.
2. **Fixed training budget:** Training was limited to 100 epochs with early stopping patience of 15. Some configurations may benefit from a larger training budget.
3. **Class-level analysis:** The aggregate accuracy and macro-F1 results do not show which individual classes are most difficult. Per-class precision, recall, F1 scores, and confusion matrices would provide further insight.
4. **Split selection for tuning:** Hyperparameter selection uses validation macro-F1 on official split 0. A stronger protocol would tune using validation performance averaged across multiple official splits.
5. **Full-batch GraphSAGE:** The current implementation uses full-batch `SAGEConv` rather than neighbor sampling. A sampled implementation could better demonstrate GraphSAGE's scalability-oriented design.
6. **Hardware dependence:** Efficiency results were obtained using CPU execution. GPU performance and peak GPU memory usage were not evaluated.
7. **Random edge corruption:** The robustness experiment considers independently sampled random edge removal. Other forms of graph corruption, such as targeted edge removal or feature perturbation, remain unexplored.
8. **Run variability:** Five runs provide a useful initial estimate of variability, but the standard deviations—especially for Flickr GraphSAGE and Amazon-Ratings GPR-GNN—show that performance can vary across runs.

## 9. Reproducibility

The fresh experiment records contain:
- 45 final result rows in `results.csv`.
- 27 tuning rows in `tuning.csv`.
- Nine selected configurations in `best_configs.csv`.
- Nine aggregate rows in `summary.csv`.
- 90 Flickr robustness evaluations in `flickr_robustness.csv`.

The tuning records and selected-configuration records were cross-checked: each of the nine selected configurations corresponds to the highest validation macro-F1 among the three candidate records for its model–dataset pair.

The experiment pipeline:
- Loads all three datasets.
- Tunes each model–dataset combination using validation macro-F1.
- Evaluates selected configurations over five runs.
- Saves final model checkpoints and experiment records.
- Runs Flickr robustness analysis using the saved checkpoints.
- Generates aggregate summaries and figures.

The corrected tuning pipeline avoids test-label evaluation during hyperparameter selection. Test metrics are calculated during final evaluation after configuration selection.

### Reproduction Commands

From the project root, with the virtual environment activated:

**Run the full experiment:**

```powershell
$env:PYTHONPATH = "src"
python -m gnn_project.run_experiments --output-root outputs_final --clean-output
```

**Run Flickr robustness analysis:**

```powershell
$env:PYTHONPATH = "src"
python -m gnn_project.flickr_analysis --output-root outputs_final --overwrite
```

**Generate summaries and figures:**

```powershell
$env:PYTHONPATH = "src"
python -m gnn_project.make_plots --output-root outputs_final
```

The `--clean-output` option clears generated artifacts in the selected output directory before writing new results. In the command above, that directory is `outputs_final/`. It does not delete downloaded datasets.

## 10. Generated Artifacts

The verified final experiment artifacts are stored under `outputs_final/`:

| Artifact | Description |
|---|---|
| `results.csv` | Final test results for all 45 runs |
| `tuning.csv` | Hyperparameter tuning records (27 rows) |
| `best_configs.csv` | Selected configuration for each of the nine model–dataset pairs |
| `summary.csv` | Aggregate means, standard deviations, and median inference latency (9 rows) |
| `dataset_summary.jsonl` | Dataset statistics and split information |
| `flickr_robustness.csv` | Flickr edge-removal evaluation results (90 rows) |
| `checkpoints/` | Saved model weights and metadata |
| `figures/test_accuracy.png` | Accuracy comparison |
| `figures/test_macro_f1.png` | Macro-F1 comparison |
| `figures/flickr_efficiency.png` | Flickr efficiency comparison |
| `figures/flickr_edge_robustness.png` | Flickr robustness comparison |

The separate `outputs_check/` directory contains reduced mini-run outputs used for pipeline verification. It is not part of the final 45-run evaluation and its metrics should not be mixed with the final results.

## 11. Conclusion

This project compared GCN, GraphSAGE, and GPR-GNN across Actor, Amazon-Ratings, and Flickr using a consistent transductive node-classification evaluation framework.

The fresh results demonstrate that architecture performance depends on dataset characteristics. GPR-GNN performs best on Actor, GraphSAGE performs best on Amazon-Ratings, and GCN performs best on Flickr in terms of both reported mean accuracy and macro-F1.

The efficiency experiment shows that GPR-GNN has the lowest measured mean training-loop time and median inference latency on Flickr in the tested CPU implementation, while GCN achieves the strongest classification performance.

The robustness experiment shows that GPR-GNN experiences the smallest mean accuracy reduction under random edge removal, while GCN retains the highest absolute accuracy at every tested removal level.

Together, the experiments illustrate the importance of evaluating GNN architectures across multiple datasets and multiple performance dimensions rather than relying on a single metric.

## 12. Follow-up: Residual Depth and Class-Balanced Training

After the presentation, the models were extended to support 3- and 4-layer variants with LayerNorm-based residual hidden blocks. GPR-GNN uses the extra layers in its feature MLP; GCN and GraphSAGE use extra graph-convolution layers. The original two-layer models remain available. A sixth tuning candidate uses inverse-square-root class weights in cross-entropy, normalized to mean one. The six candidates (the original three, two deeper residual variants, and one class-weighted variant) were selected by validation macro-F1 on split 0; each selected configuration was evaluated over the same five seeds/splits as the baseline.

The table reports mean test metrics over five runs. Macro-F1 change is relative to the baseline means in Section 5, in percentage points.

| Dataset | Model | Selected configuration | Accuracy (%) | Macro-F1 (%) | Macro-F1 change (pp) |
|---|---|---|---:|---:|---:|
| Actor | GCN | 2-layer, class-weighted | 26.80 ± 0.68 | 24.65 ± 0.73 | +0.48 |
| Actor | GraphSAGE | 2-layer, class-weighted | 34.34 ± 0.43 | 32.78 ± 0.64 | +1.75 |
| Actor | GPR-GNN | 2-layer, class-weighted | 33.59 ± 0.61 | 32.29 ± 0.57 | +0.14 |
| Amazon-Ratings | GCN | 2-layer, class-weighted | 42.11 ± 0.43 | 27.05 ± 0.95 | +5.29 |
| Amazon-Ratings | GraphSAGE | 2-layer, class-weighted | 42.11 ± 0.48 | 30.82 ± 1.19 | +7.44 |
| Amazon-Ratings | GPR-GNN | 2-layer, class-weighted | 41.86 ± 0.80 | 31.68 ± 0.80 | +9.03 |
| Flickr | GCN | 2-layer, unweighted | 48.70 ± 1.38 | 16.83 ± 1.62 | -0.25 |
| Flickr | GraphSAGE | 4-layer, residual | 41.90 ± 2.89 | 10.24 ± 2.49 | -4.02 |
| Flickr | GPR-GNN | 2-layer, unweighted | 45.88 ± 1.80 | 15.32 ± 1.88 | -0.01 |

Class weighting was selected for all Actor and Amazon-Ratings models and substantially improved Amazon-Ratings macro-F1, with only small accuracy changes. It was not selected for Flickr. The deeper residual candidate was selected only for Flickr GraphSAGE; its macro-F1 was lower than the original GraphSAGE baseline. Thus, residual connections make deeper models available and trainable, but this limited validation search does not show that additional depth is universally beneficial. GCN remains the strongest Flickr model, while GPR-GNN now has the highest Amazon-Ratings macro-F1.

The follow-up comprises 54 tuning evaluations and 45 final evaluations. Its checkpoints, summary tables, plots, and Flickr robustness results are in `outputs_improved/`; the original baseline artifacts remain unchanged in `outputs_final/`. As with the baseline, selection uses split 0 and six candidates are not an exhaustive search, so improvements should be interpreted as measured results rather than guaranteed general gains.

## 13. References

- Pei et al., [Geom-GCN: Geometric Graph Convolutional Networks](https://arxiv.org/abs/2002.05287).
- Zeng et al., [GraphSAINT: Graph Sampling Based Inductive Learning Method](https://arxiv.org/abs/1907.04931).
- Platonov et al., [A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really Making Progress?](https://arxiv.org/abs/2302.11640).
- GPR-GNN, [Adaptive Universal Generalized PageRank Graph Neural Network](https://arxiv.org/abs/2006.07988).
- [PyTorch Geometric dataset documentation](https://pytorch-geometric.readthedocs.io/en/latest/modules/datasets.html).
