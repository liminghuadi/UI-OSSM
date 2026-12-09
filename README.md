# UI-OSSM

UI-OSSM uses reliability-guided state-space imputation to classify patients when entire omics assays are missing. The experiments use fixed training and test splits for BRCA, LGG, ROSMAP, and LUAD. BRCA, LGG, and ROSMAP use mRNA expression, DNA methylation, and miRNA expression. LUAD uses mRNA expression and DNA methylation.

## Data and checkpoints

The repository includes the fixed training and test splits in [BRCA](BRCA/), [LGG](LGG/), [ROSMAP](ROSMAP/), and [LUAD](LUAD/). Each directory contains the class labels (`labels_tr.csv` and `labels_te.csv`), numbered feature matrices (such as `1_tr.csv` and `1_te.csv`), and feature names. BRCA, LGG, and ROSMAP use file numbers 1–3. LUAD uses file numbers 1–2.

| Dataset | Data source |
| --- | --- |
| BRCA, ROSMAP | Preprocessed splits from [MOGONET](https://github.com/txWang/MOGONET). BRCA file numbers follow the order documented below. See the [upstream license notice](MOGONET-LICENSE.txt). |
| LGG | Preprocessed TCGA split distributed with the [CLCLSA benchmark](https://github.com/MIILab-MTU/CLCLSA/tree/main/LGG). |
| LUAD | Fixed split reconstructed from public TCGA Pan-Cancer Atlas data via [UCSC Xena](https://xena.ucsc.edu/download-data/) and the [cBioPortal DataHub LUAD cohort](https://github.com/cBioPortal/datahub/tree/master/public/luad_tcga_pan_can_atlas_2018). |

If you have archived checkpoints, place `model_best.pt`, `normalization.npz`, and `test_mixed_availability.npy` together in the corresponding seed directory under `result/`. With the included data splits, `run_results.sh` can train and test seeds whose checkpoints are missing.

### BRCA input order and archived labels

Training and inference read the BRCA matrices in numerical order. Use the table below to interpret omics-specific results from archived checkpoints and the labels printed when evaluating those checkpoints.

| File number | Omics data | Features | Archived label |
| --- | --- | ---: | --- |
| `1` | mRNA expression | 1,000 | `mRNA` |
| `2` | miRNA expression | 503 | `DNAm` |
| `3` | DNA methylation | 1,000 | `miRNA` |

The archived label `mRNA+DNAm` therefore refers to mRNA and miRNA expression, and `mRNA+miRNA` refers to mRNA expression and DNA methylation. The overall `Mixed` metrics aggregate predictions for all test patients using their assigned masks and are unaffected by the group names.

## Experiment configurations

Each `result/<dataset>/All-<percentage>%/summary.json` contains the training configuration for five random seeds (42, 142, 242, 342, and 442). The percentage in `All-<percentage>%` is the target proportion of patients with all omics assays available. Each dataset has five settings (0%, 25%, 50%, 75%, and 100%).

## Runtime environment

We verified the Mixed test results for all 100 archived checkpoints across the four datasets using an NVIDIA GPU on Ubuntu 26.04 LTS under WSL2. The default state-space model uses CUDA kernels from `mamba-ssm` and requires an NVIDIA GPU accessible to PyTorch.

| Component | Verified version or hardware |
| --- | --- |
| Operating system | Ubuntu 26.04 LTS under WSL2 |
| GPU | NVIDIA GeForce RTX 5060 Ti (8 GB VRAM) |
| Python | 3.10.20 |
| PyTorch | 2.7.1+cu128 (CUDA 12.8 build) |
| mamba-ssm | 2.3.2.post1 |
| Triton | 3.3.1 |
| NumPy | 2.2.6 |
| scikit-learn | 1.7.2 |
| einops | 0.8.2 |

Check that PyTorch can access the GPU and import the selective scan operator.

```bash
python -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU unavailable'; from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

## Training and evaluation

Activate the Python environment above and run these commands from the repository root in Bash on Linux or WSL.

```bash
bash run_results.sh BRCA 0 42  # BRCA, All-0%, seed 42
bash run_results.sh BRCA 0     # All five seeds for this setting
bash run_results.sh            # All datasets, settings, and seeds
```

For each dataset, setting, and seed, the script looks for a checkpoint in `result/<dataset>/All-<percentage>%/seed_<seed>/` first and then in `runs/All-<percentage>%/<dataset>/seed_<seed>/`. If neither directory contains `model_best.pt`, the script reads the corresponding `summary.json`, trains the missing seed, selects the best checkpoint by validation Mixed accuracy, and evaluates it using a fixed Mixed test mask. It saves the checkpoint, normalization statistics, test mask, and results in the seed directory under `runs/`. For each setting, the script reports accuracy, weighted F1, macro F1, and AUC as percentages.

### Evaluate a single checkpoint

With the checkpoint, normalization statistics, and fixed test mask in place, run the following command.

```bash
python infer.py "result/BRCA/All-0%/seed_42/model_best.pt" --mixed
```

The command prints the Mixed test metrics. Pass `--output metrics.json` to save them. When `--mixed` is omitted, the script evaluates each omics availability pattern separately on the full test set.

### Retrain from a saved configuration

```bash
python train.py --config "result/BRCA/All-0%/summary.json"
```

Replace the dataset and setting in the path to run any of the other 19 configurations. The command reads the training parameters and seed list, loads the data from the repository, and saves new outputs under `runs/All-<percentage>%/<dataset>/`. To save a rerun to a separate directory, pass `--save_path`. See `python train.py --help` for the available options.

## Code overview

| File | Purpose |
| --- | --- |
| `run_results.sh` | Evaluate saved checkpoints or train and evaluate missing seeds |
| `train.py` | Train models, select checkpoints on the validation set, and summarize test metrics |
| `infer.py` | Load checkpoints and normalization statistics for test-set evaluation |
| `ui_ossm.py` | UI-OSSM architecture, imputation modules, and classification heads |
| `mamba_layer.py` | Reliability-guided state-space updates |
| `backbone_layers.py` | Optional backbone layers |
| `data_loader.py`, `mask_strategy.py` | Load and normalize data and generate omics availability masks |
