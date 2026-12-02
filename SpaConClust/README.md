# SpaConClust

SpaConClust identifies spatial domains in spatial transcriptomics sections. It combines a gated multiscale graph encoder with spatially regularized contrastive training, then clusters the learned embeddings with a full-covariance Gaussian mixture model.

This repository contains the SpaConClust training and evaluation code and the ablation and sensitivity scripts. Download study inputs separately from their original sources.

## Installation

The code was tested with Python 3.13. Create a virtual environment, activate it, and install the dependencies:

```text
python -m pip install -r requirements.txt
```

For GPU runs, install the PyTorch 2.7.1 build compatible with your hardware and CUDA environment. `--device auto` uses CUDA when PyTorch detects it. Use `--device cpu` to run on the CPU.

## Quick run

Generate synthetic data and run one epoch per training phase to check the installation:

```text
python examples/make_demo_data.py results/smoke/demo.h5ad
python code/main_multi.py --dataset h5ad --data-dir results/smoke --sample demo --seeds 42 --phase1 1 --phase2 1 --phase3 1 --device cpu --output-dir results/smoke/run
```

The full configuration uses 400, 200, and 500 epochs and seeds `42, 123, 456, 789, 999`. It normalizes expression, applies `log1p`, selects up to 3,000 highly variable genes using the Seurat v3 method, scales the features, and computes 50 principal components.

## Study inputs

For a flat AnnData input, place `sample.h5ad` inside the `--data-dir` directory and pass `--dataset h5ad --sample sample`. The expression matrix should have spots as rows and genes as columns, with unique spot IDs, spatial coordinates in `obsm['spatial']`, and a reference label for each evaluated spot in `obs['ground_truth']`. The evaluation follows the known-domain-count protocol, so the number of reference classes sets the number of mixture components. The default PCA requires more than 50 spots and more than 50 retained features.

For a directory-based input, put each sample under `<data-dir>/<dataset-folder>/<sample-id>/`. Provide a 10x `.h5` expression file or a `.h5ad` file, barcode-indexed metadata and reference labels. The Visium loader reads coordinates from `metadata.tsv` or falls back to `spatial/tissue_positions_list.csv`. DLPFC reference labels may be supplied in a two-column, tab-separated truth file with spot IDs and class labels and no header.

| `--dataset` | Folder below `--data-dir` | Source |
| --- | --- | --- |
| `10x_DLPFC` | `10x_DLPFC` | [Maynard et al., human DLPFC](https://doi.org/10.1038/s41593-020-00787-0) |
| `human_breast_cancer` | `Human_breast_cancer` | [10x Genomics Block A, Section 1](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-1-0) and [SEDR reference annotations](https://github.com/JinmiaoChenLab/SEDR_analyses/blob/master/data/BRCA1/metadata.tsv) |
| `mouse_anterior_brain` | `Mouse_anterior_brain` | Visium anterior brain section with reference labels |
| `h5ad` | Directly in `--data-dir` | Prepared AnnData inputs, including renal cell carcinoma [GSM5924030](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5924030) from [GSE175540](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175540) |

The [GSE304466 single-cell reference](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304466) belongs to the RCC downstream analysis. It is separate from the spatial input to SpaConClust.

## Run an experiment

```text
python code/main_multi.py --dataset 10x_DLPFC --data-dir datasets --sample 151507 --output-dir results/dlpfc
python run_ablation.py --dataset 10x_DLPFC --data-dir datasets --sample 151507 --seeds 42 123 456 789 999 --output-dir results/ablation
```

Use `--all-samples --list-samples` with `code/main_multi.py` to inspect available inputs. `run_sensitivity.py --help` shows the parameter sweep options. The ablation and sensitivity scripts use the diagnostic training path.

The standard benchmark uses a base learning rate of `0.005`. The RCC case analysis uses `0.001` on the prepared GSM5924030 input. The command below assumes the corresponding processed file is available under `datasets/`:

```text
python code/main_multi.py --dataset h5ad --data-dir datasets --sample GSM5924030_ffpe_c_2_filtered_feature_bc_matrix_processed --learning-rate 0.001 --output-dir results/rcc_tuned
```

## Outputs

The main runner writes `summary.json`, `per_seed_metrics.csv`, and per-seed labels and embeddings below the selected output path. The summary reports the mean and standard deviation of ARI, NMI and purity across seeds. The top-level `labels.csv` is a separate partition obtained by clustering averaged embedding coordinates. The runner also writes a `results_*.csv` file for the selected samples.

The contrastive objective uses Barlow Twins (Zbontar et al., ICML 2021).
