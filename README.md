# UI-OSSM

本项目用于在整种组学缺失的条件下进行患者分类。四个数据集分别放在项目根目录的 `BRCA/`、`LGG/`、`ROSMAP/` 和 `LUAD/` 中。前三个队列使用 mRNA、DNA 甲基化和 miRNA，LUAD 使用 mRNA 和 DNA 甲基化。数据加载器直接使用各目录的固定训练集和测试集。

### BRCA 输入顺序与归档结果标签

BRCA 的训练和推理均按文件编号 `1 → 2 → 3` 读取数据。按下表解释归档结果和使用归档模型时输出的组学标签。

| 文件编号 | 实际组学 | 特征数 | 归档标签 |
| --- | --- | ---: | --- |
| `1` | mRNA 表达 | 1,000 | `mRNA` |
| `2` | miRNA 表达 | 503 | `DNAm` |
| `3` | DNA 甲基化 | 1,000 | `miRNA` |

归档标签 `DNAm` 对应实际的 miRNA，`miRNA` 对应实际的 DNA 甲基化。双组学结果也按此对应关系解读，例如 `mRNA+DNAm` 表示 mRNA 与 miRNA，`mRNA+miRNA` 表示 mRNA 与 DNA 甲基化。整体 `Mixed` 指标汇总所有测试样本，其数值与这些分组标签的命名无关。

## 使用本仓库

本仓库提供源码和实验配置。运行前，请将四个数据集的固定划分文件放在上文所列目录中。每个目录需要 `labels_tr.csv`、`labels_te.csv` 和按编号排列的 `*_tr.csv`、`*_te.csv`。BRCA、LGG 和 ROSMAP 使用编号 1–3，LUAD 使用编号 1–2。

如已取得归档权重，请按下文的目录结构放置 `model_best.pt`、`normalization.npz` 和 `test_mixed_availability.npy`。仅准备好数据时，`run_results.sh` 会根据随附配置训练并测试缺少权重的种子。

## 实验配置

`result/<数据集>/All-<比例>%/summary.json` 保存五个随机种子（42、142、242、342、442）的训练配置。`All` 后的比例指具有完整组学输入的患者比例。每个数据集有 0%、25%、50%、75%、100% 五种设置。


## 运行环境

我们在 WSL2 的 Ubuntu 26.04 LTS 环境下，使用 NVIDIA GPU 验证了四个数据集上全部 100 个归档模型的 Mixed 测试结果。硬件配置和软件版本见下表。默认状态空间模型通过 `mamba-ssm` 的 CUDA 算子运行，需要可供 PyTorch 使用的 NVIDIA GPU。

| 组件 | 已验证的版本或型号 |
| --- | --- |
| 操作系统 | WSL2，Ubuntu 26.04 LTS |
| GPU | NVIDIA GeForce RTX 5060 Ti（8 GB 显存） |
| Python | 3.10.20 |
| PyTorch | 2.7.1+cu128（CUDA 12.8 构建） |
| mamba-ssm | 2.3.2.post1 |
| Triton | 3.3.1 |
| NumPy | 2.2.6 |
| scikit-learn | 1.7.2 |
| einops | 0.8.2 |

运行前可在当前 Python 环境中检查 GPU 和模型所需的扫描算子：

```bash
python -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU unavailable'; from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

## 运行

在项目根目录执行以下命令。

`run_results.sh` 会为每个数据集、完整输入比例和随机种子单独选择训练或测试。在 Linux 或 WSL 的 Bash 中激活上述 Python 环境后运行：

```bash
bash run_results.sh BRCA 0 42     # BRCA，All-0%，种子 42
bash run_results.sh BRCA 0        # 同一设置的五个种子
bash run_results.sh               # 四个数据集的全部设置和种子
```

脚本优先测试 `result/<数据集>/All-<比例>%/seed_<种子>/model_best.pt`，其次复用 `runs/All-<比例>%/<数据集>/seed_<种子>/model_best.pt`。两处均无权重时，脚本读取对应的 `result/<数据集>/All-<比例>%/summary.json`，仅训练该种子，按验证集选出最佳模型并在固定 Mixed 测试掩码上评估。新权重、归一化参数、测试掩码和结果保存在上述 `runs` 种子目录中。每组运行结束时，终端汇总 ACC、Weighted F1、Macro F1 和 AUC。

准备好归档模型、归一化参数和固定测试掩码后，可以直接核对一个种子的 Mixed 测试结果：

```bash
python infer.py "result/BRCA/All-0%/seed_42/model_best.pt" --mixed
```

默认在终端输出 Mixed 指标。使用 `--output 文件名.json` 可以保存该次评估。省略 `--mixed` 时，推理程序改为将每种可用组学组合分别应用于整批测试患者。

使用论文中的指定配置重新训练：

```bash
python train.py --config "result/BRCA/All-0%/summary.json"
```

将路径中的队列和比例替换成相应目录即可运行其他 19 组配置。程序读取归档中的五个种子及训练参数，使用当前项目的数据目录，并将新训练结果写入 `runs/All-<比例>%/<数据集>/`。同一配置再次运行会写入同一输出位置，使用 `--save_path` 可指定另一个输出根目录。自定义训练选项见 `python train.py --help`。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| `train.py` | 训练、验证选模和测试指标汇总 |
| `infer.py` | 加载模型、归一化参数和测试数据进行推理评估 |
| `ui_ossm.py` | UI-OSSM 模型、插补模块和分类头 |
| `mamba_layer.py` | 可靠性引导的状态空间更新 |
| `backbone_layers.py` | 模型构造函数引用的可选骨干层 |
| `data_loader.py`、`mask_strategy.py` | 读取数据、归一化和生成可用性掩码 |
