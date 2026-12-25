# Multimodal VQA and VQA Studio

[![Docs](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml)
[![CD HF BEiT-3](https://img.shields.io/github/actions/workflow/status/dongtingshuo/multimodal-vqa/publish-hf-beit3-base-vqa-v2.yml?branch=main&event=push&label=CD%20HF%20BEiT-3)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/publish-hf-beit3-base-vqa-v2.yml)
[![CD HF Space - GPU pending](https://img.shields.io/badge/CD%20HF%20Space-GPU%20pending-orange?style=flat)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/publish-hf-space.yml) [![HF Space preflight](https://img.shields.io/github/actions/workflow/status/dongtingshuo/multimodal-vqa/publish-hf-space.yml?branch=main&event=workflow_dispatch&label=HF%20Space%20preflight)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/publish-hf-space.yml)
[![CD HF ViLT](https://img.shields.io/github/actions/workflow/status/dongtingshuo/multimodal-vqa/publish-hf-vilt-b32-vqa-v2.yml?branch=main&event=push&label=CD%20HF%20ViLT)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/publish-hf-vilt-b32-vqa-v2.yml)
[![CI](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch VQA](https://img.shields.io/badge/PyTorch-VQA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![BEiT-3](https://img.shields.io/badge/Hugging%20Face-BEiT--3-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/TingshuoDong/beit3-base-vqa-v2)
[![ViLT](https://img.shields.io/badge/Hugging%20Face-ViLT-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/TingshuoDong/vilt-b32-vqa-v2)

![Dataset](https://img.shields.io/badge/Dataset-VQA%20v2%20%2F%20COCO%202014-334155?style=flat)
[![BEiT-3 official val](https://img.shields.io/badge/BEiT--3%20official%20val-74.22%25-334155?style=flat)](https://huggingface.co/TingshuoDong/beit3-base-vqa-v2)
[![ViLT official val](https://img.shields.io/badge/ViLT%20official%20val-68.42%25-334155?style=flat)](https://huggingface.co/TingshuoDong/vilt-b32-vqa-v2)
[![BEiT-3 release](https://img.shields.io/badge/BEiT--3%20release-beit3--a--v1-334155?style=flat)](https://github.com/dongtingshuo/multimodal-vqa/releases/tag/beit3-a-v1)
[![ViLT release](https://img.shields.io/badge/ViLT%20release-v0.3.0-334155?style=flat)](https://github.com/dongtingshuo/multimodal-vqa/releases/tag/v0.3.0)
![UI](https://img.shields.io/badge/UI-Gradio-F97316?style=flat)
![Native app](https://img.shields.io/badge/Native%20app-macOS-F05138?style=flat)
[![Tests](https://img.shields.io/badge/Tests-pytest%20%2F%20package%20build-334155?style=flat)](.github/workflows/ci.yml)
[![CI Python](https://img.shields.io/badge/CI%20Python-3.10%20%2F%203.12-3776AB?style=flat)](.github/workflows/ci.yml)

基于 PyTorch 的多模态视觉问答系统，面向 VQA v2.0 与 COCO 2014。支持可复现训练、官方协议评估、命令行推理、Gradio 演示和原生 macOS 应用 VQA Studio。

A PyTorch visual question answering system for VQA v2.0 and COCO 2014, with reproducible training, official-protocol evaluation, CLI inference, a Gradio demo, and the native VQA Studio app for macOS.

## Project Status / 项目状态

| Track | Status | Hard accuracy | Internal VQA | Official VQA val (%) |
| --- | --- | ---: | ---: | ---: |
| BEiT-3 Base A (best: epoch 9 of 10) | **Recommended model / 首选模型** | **0.6667** | **0.7546** | **74.22** |
| ViLT seed-42 checkpoint (`v0.3.0`) | Public fallback / 公开下载备选 | 0.6126 | 0.7101 | 68.42 |
| ViLT T4x2 continuation (Kaggle V34) | Evaluated experiment; not promoted / 已评测实验；未晋升 | 0.6084 | 0.7067 | 68.08 |
| Staged cross-attention checkpoint (`v0.2.0`) | Archived comparison release / 历史对照版本 | 0.5239 | 0.6233 | Not evaluated |
| Legacy checkpoint (`v0.1.0`) | Archived release / 历史发布 | 0.4775 | Not recorded | Not evaluated |

BEiT-3 A is the recommended model because its selected epoch-9 checkpoint scored **74.22** over all 214,354 public validation questions in two matching runs of the official toolkit, **5.80 points** above ViLT. This is not a hidden test-server result. See the [model release](https://github.com/dongtingshuo/multimodal-vqa/releases/tag/beit3-a-v1), [metrics](docs/evaluation/beit3-a-official-vqa-metrics.json), and [provenance](docs/evaluation/beit3-a-official-vqa-provenance.json). ViLT remains a public fallback.

首选 BEiT-3 A：第 9 轮最佳权重在全部 214,354 道公开验证题上经官方工具两次复评均为 **74.22**，较 ViLT 高 **5.80 分**。这不是隐藏测试服务器成绩。见[模型发布页](https://github.com/dongtingshuo/multimodal-vqa/releases/tag/beit3-a-v1)、[指标](docs/evaluation/beit3-a-official-vqa-metrics.json)和[核验记录](docs/evaluation/beit3-a-official-vqa-provenance.json)。ViLT 仍可公开下载作为备选。

Internal metrics cover 210,834 examples for BEiT-3 A and 209,608 for ViLT. Cross-model comparisons use the official full-split scores. / BEiT-3 A 和 ViLT 的内部指标分别覆盖 210,834 和 209,608 条样本；跨模型比较使用全量官方协议分数。

The ViLT run completed through the configured early-stopping rule at epoch 7, selected epoch 5, and exported predictions for all 214,354 validation questions. The official VQA Evaluation Toolkit reports `68.42` on the VQA v2 validation annotations. This is an official-protocol local validation result, not a test-dev/test-standard leaderboard submission.

ViLT 任务已按配置在 epoch 7 触发早停，最佳权重来自 epoch 5，并已导出全部 214,354 条验证预测。官方 VQA Evaluation Toolkit 在 VQA v2 验证标注上的得分为 `68.42`。这是采用官方协议的本地验证结果，不是 test-dev/test-standard leaderboard 提交成绩。

Kaggle V34 continued the same ViLT run from epoch 4 and stopped after epoch 6. Its official VQA v2 validation score is `68.08`, 0.34 percentage points below ViLT `v0.3.0`, so it did not replace that release. See the [full experiment report](docs/EXPERIMENT_REPORT.md) and [complete official metrics](docs/evaluation/kaggle-v34-official-vqa-metrics.json).

Kaggle V34 从第 4 轮续训，并在第 6 轮早停。官方 VQA v2 验证分数为 `68.08`，比 ViLT `v0.3.0` 低 0.34 分，未替换该版本的权重。详见[完整实验报告](docs/EXPERIMENT_REPORT.md)和[官方评测分项指标](docs/evaluation/kaggle-v34-official-vqa-metrics.json)。

## Core Capabilities / 核心能力

- **Multimodal architecture / 多模态架构**: ViLT joint vision-language transformer plus the established ResNet-50/DistilBERT cross-attention family.
- **Experimental backbone / 实验性骨干**: BEiT-3 Base with verified pretrained assets and official VQA v2 preprocessing.
- **Native macOS workspace / 原生 macOS 工作台**: VQA Studio offers a local image library, question history, ranked answers, and conversation export through the same Python inference pipeline.
- **Model variants / 模型变体**: `vilt`, `text_only`, `image_only`, `baseline_concat`, `cross_attention`, and `strong_cross_attention` share one model factory and inference interface.
- **Comparison workflow / 对比流程**: lightweight report generation for validating model-variant comparison without external downloads.
- **Question-type error analysis / 问题类型错误分析**: keyword-based diagnostics for color, count, object, location, yes/no, and other questions.
- **Full VQA workflow / 完整 VQA 流程**: data preparation, vocabulary construction, training, validation, checkpointing, inference, and web demo.
- **GPU-first training / GPU 优先训练**: CUDA, AMP mixed precision, DataLoader workers, pinned memory, and persistent workers are enabled in the default config.
- **Portable execution / 多环境执行**: the same training engine supports explicit `auto`, `cpu`, `cuda`, and `mps` device selection for local machines and Kaggle.
- **Controlled fine-tuning / 受控微调**: optional frozen-to-partial backbone unfreezing, differential learning rates, gradient accumulation, and early stopping.
- **Reproducible configuration / 可复现实验配置**: all runtime settings are centralized in YAML config files.
- **VQA-aware evaluation / VQA 评估**: soft-answer VQA score, Top-5 VQA score, hard Top-1 accuracy, and per-example multilabel loss.
- **Experiment tracking / 实验记录**: run directories, epoch history, curves, parameter-group learning rates, elapsed time, environment versions, and Git commit metadata.
- **Resumable checkpoints / 可续训权重**: current checkpoints preserve model, optimizer, scheduler, AMP scaler, RNG, history, and stage state, including mid-epoch recovery for the BEiT-3 experiments; older formats remain loadable.
- **Toy demo / 玩具演示**: tiny example files support offline workflow checks for reports and diagnostics.
- **Operational demo / 可运行演示**: Gradio interface supports image upload, question input, and Top-k answer display.
- **Robust local runtime / 稳定本地运行**: demo handles missing checkpoints, occupied ports, CUDA fallback, and Hugging Face cache behavior with clear messages.

## Repository Layout / 工程结构

```text
.
├── configs/
│   ├── default.yaml          # Full GPU training config / 全量 GPU 训练配置
│   ├── baseline_frozen.yaml  # Controlled frozen baseline / 受控冻结基线
│   ├── kaggle_finetune.yaml  # Staged Kaggle fine-tuning / Kaggle 分阶段微调
│   ├── kaggle_strong.yaml    # Stronger Kaggle training recipe / Kaggle 强化训练配置
│   ├── kaggle_vilt.yaml      # ViLT comparison recipe / ViLT 对照配置
│   ├── kaggle_beit3_a_t4x2.yaml # BEiT-3 VQA-only run / BEiT-3 纯 VQA 训练
│   ├── kaggle_beit3_b_vg_t4x2.yaml # BEiT-3 + screened VG / BEiT-3 加筛选后 VG
│   ├── kaggle_beit3_c_seed123_t4x2.yaml # Independent seed / 独立随机种子复现
│   ├── cross_attention.yaml  # Cross-modal attention variant / 跨模态注意力变体
│   ├── baseline_concat.yaml  # Feature-concatenation baseline / 特征拼接基线
│   ├── text_only.yaml        # Text-only baseline / 纯文本基线
│   ├── image_only.yaml       # Image-only baseline / 纯图像基线
│   ├── demo_comparison.yaml  # Offline comparison demo / 离线对比演示
│   ├── smoke_train.yaml      # End-to-end training smoke test / 端到端训练检查
│   ├── smoke_vilt.yaml       # Offline ViLT-path smoke test / 离线 ViLT 路径检查
│   └── demo_cpu.yaml         # Lightweight smoke-test config / 轻量级 CPU 测试配置
├── examples/
│   └── toy_vqa_demo/         # Tiny public workflow sample / 极小公开流程样例
├── autodl/                    # RTX 4090D continuation workflow / AutoDL 续训流程
├── notebooks/
│   └── kaggle_train.ipynb    # Reproducible Kaggle workflow / 可复现 Kaggle 流程
├── scripts/
│   ├── prepare_vqa_data.py   # VQA v2.0 and COCO data preparation / 数据准备脚本
│   ├── download_checkpoint.py # Verified Release download / 校验 Release 权重下载
│   ├── validate_vqa_data.py  # Dataset preflight validation / 数据预检
│   ├── run_official_vqa_eval.py # Official toolkit adapter / 官方评估适配器
│   ├── prepare_official_vqa_toolkit.py # Python 3 compatibility / Python 3 兼容准备
│   ├── summarize_experiments.py # Comparison and release gate / 对比与发布门槛
│   ├── summarize_runs.py     # Run-directory leaderboard / run 目录汇总
│   ├── select_vilt_followup.py # Controlled Run-2 selector / 受控第二轮选择器
│   ├── benchmark_beit3_batch.py # T4 batch-capacity benchmark / T4 batch 容量测试
│   ├── smoke_beit3_distributed.py # Dual-GPU save/resume smoke / 双卡保存续训检查
│   ├── prepare_beit3_runtime_config.py # Apply measured batch / 应用实测 batch
│   ├── estimate_beit3_runtime.py # Data-sized runtime estimate / 按数据规模估算耗时
│   ├── prepare_visual_genome_qa.py # Leakage-screened VG preparation / VG 泄漏筛查
│   ├── create_beit3_replication_config.py # Winner-recipe seed-123 config / 胜出配方 seed-123 配置
│   ├── run_model_comparison.py
│   └── run_error_analysis.py
├── tests/
│   └── test_*.py             # Offline unit and workflow tests / 离线单元与流程测试
├── vqa_project/
│   ├── beit3.py              # Optional BEiT-3 backbone and asset checks / 可选 BEiT-3 骨干与权重校验
│   ├── analysis/             # Error-analysis utilities / 错误分析工具
│   ├── answers.py            # Answer normalization and vocabulary / 答案规范化与词表
│   ├── config.py             # YAML config loading and device resolution / 配置加载与设备解析
│   ├── data.py               # Dataset and collator / 数据集与批处理
│   ├── engine.py             # Training, evaluation, checkpoints / 训练、评估与权重保存
│   ├── hf.py                 # Hugging Face model helpers / Hugging Face 加载辅助
│   ├── inference.py          # Single-image inference / 单图推理
│   ├── tracking.py           # History, curves, runtime metadata / 历史、曲线与运行元数据
│   ├── training.py           # Fine-tuning and resume strategy / 微调与续训策略
│   └── model.py              # Multimodal VQA model / 多模态模型
├── train.py                  # Training entrypoint / 训练入口
├── evaluate.py               # Evaluation entrypoint / 评估入口
├── infer.py                  # CLI inference entrypoint / 命令行推理入口
├── demo.py                   # Gradio web demo / Web 演示入口
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

## Environment / 环境准备

Python 3.10+ is required. For GPU training, use a CUDA-enabled PyTorch build that matches your NVIDIA driver.

需要 Python 3.10+。如果进行 GPU 训练，请安装与 NVIDIA 驱动匹配的 CUDA 版 PyTorch。

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

Development dependencies / 开发依赖：

```bash
pip install -r requirements-dev.txt
```

Check CUDA availability / 检查 CUDA：

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Data Preparation / 数据准备

Default data root / 默认数据目录：

```text
data/vqa
```

Full training requires:

全量训练需要：

- VQA v2.0 train/val annotations and questions
- COCO 2014 `train2014` and `val2014` images
- An answer vocabulary saved to `data/answer_vocab.json`

Prepare full data / 准备全量数据：

```bash
python scripts/prepare_vqa_data.py --root data/vqa --full-coco-images --answer-vocab-size 3000
```

Validate an existing local or Kaggle dataset before training / 训练前验证本地或 Kaggle 数据：

```bash
python scripts/validate_vqa_data.py --root data/vqa --sample-images 20 --strict-full
```

Expected structure / 目标结构：

```text
data/
├── answer_vocab.json
└── vqa/
    ├── train2014/
    ├── val2014/
    ├── v2_OpenEnded_mscoco_train2014_questions.json
    ├── v2_mscoco_train2014_annotations.json
    ├── v2_OpenEnded_mscoco_val2014_questions.json
    └── v2_mscoco_val2014_annotations.json
```

COCO image archives are large. Keep dataset files outside Git.

COCO 图片压缩包体积较大，数据文件不应提交到 Git。

The downloader resumes `.part` files and verifies known archive sizes, checksums, ZIP CRC values, and extraction paths.

下载器支持从 `.part` 文件断点续传，并校验已知压缩包大小、校验和、ZIP CRC 与解压路径。

## Trained Checkpoint / 已训练模型

### Recommended: BEiT-3 A / 首选：BEiT-3 A

Download the [BEiT-3 inference bundle](https://github.com/dongtingshuo/multimodal-vqa/releases/download/beit3-a-v1/beit3-a-vqa-v2-inference.zip) and the [SHA-256 checksum](https://github.com/dongtingshuo/multimodal-vqa/releases/download/beit3-a-v1/SHA256SUMS.txt). The 926 MB ZIP contains the verified epoch-9 `best.pt` (update 30,763) and `beit3.spm`. This is an FP32 inference package, not a training-resume checkpoint. See the [release notes](docs/releases/beit3-a-v1.md).

下载 [BEiT-3 推理包](https://github.com/dongtingshuo/multimodal-vqa/releases/download/beit3-a-v1/beit3-a-vqa-v2-inference.zip)和 [SHA-256 校验文件](https://github.com/dongtingshuo/multimodal-vqa/releases/download/beit3-a-v1/SHA256SUMS.txt)。ZIP 约 926 MB，包含已核验的第 9 轮 `best.pt`（更新步 30,763）及 `beit3.spm`。这是 FP32 推理包，不能用于断点续训。见[发布说明](docs/releases/beit3-a-v1.md)。

```bash
python -m pip install -e '.[beit3]'
python infer.py --checkpoint /path/to/beit3-a-vqa-v2/best.pt --device cpu \
  --image /path/to/image.jpg --question "What is in the image?"
```

The same checkpoint path can be used with `demo.py --checkpoint` or in VQA Studio Settings. The checkpoint supplies its model architecture and preprocessing. / 同一路径可用于 `demo.py --checkpoint` 或 VQA Studio 设置。模型结构和预处理由权重内嵌的配置提供。

### Public Fallback: ViLT / 公开下载备选：ViLT

The download script retrieves ViLT `v0.3.0`, not BEiT-3. / 下载脚本获取 ViLT `v0.3.0`，不是 BEiT-3。

```bash
python scripts/download_checkpoint.py
```

- [GitHub Release](https://github.com/dongtingshuo/multimodal-vqa/releases/tag/v0.3.0)
- [Direct checkpoint download / 权重直链](https://github.com/dongtingshuo/multimodal-vqa/releases/download/v0.3.0/best.pt)
- SHA256: `0cce251f02a7b5349b90c0a6e41850168cc01a700f36fe03663887bae7dbf213`
- Size / 大小: `1,409,005,580` bytes
- Internal validation / 内部验证: hard accuracy `0.6126`, VQA score `0.7101`, Top-5 VQA score `0.8908`
- Official VQA v2 validation / 官方 VQA v2 验证: overall `68.42`, yes/no `85.88`, other `60.40`, number `48.54`
- [Evaluation provenance / 评测溯源](docs/evaluation/v0.3.0-official-vqa.md)
- [Answer coverage and error diagnostics / 答案覆盖率与错误诊断](docs/evaluation/v0.3.0-vilt-diagnostics.md)
- Runtime assets / 运行依赖: `dandelin/vilt-b32-mlm-itm` and `dandelin/vilt-b32-finetuned-vqa`

## Training / 模型训练

Default full-training command / 默认全量训练命令：

```bash
python train.py --config configs/default.yaml --device auto
```

Explicit execution modes / 显式选择运行设备：

```bash
python train.py --config configs/default.yaml --device cuda
python train.py --config configs/demo_cpu.yaml --device cpu
```

Single- and multi-GPU CUDA / 单卡与多卡 CUDA：

```bash
python train.py --config configs/kaggle_vilt.yaml --device cuda
torchrun --standalone --nproc_per_node=2 train.py --config configs/kaggle_vilt.yaml --device cuda
```

DDP preserves the configured global effective batch by default. See [Distributed Training / 单卡与多卡训练](docs/DISTRIBUTED_TRAINING.md) for resume behavior and Kaggle GPU selection.

DDP 默认保持配置的全局有效 batch。续训规则与 Kaggle GPU 选择见[单卡与多卡训练文档](docs/DISTRIBUTED_TRAINING.md)。

Controlled frozen baseline and staged fine-tuning / 受控冻结基线与分阶段微调：

```bash
python train.py --config configs/baseline_frozen.yaml --device cuda
python train.py --config configs/kaggle_finetune.yaml --device cuda
python train.py --config configs/kaggle_strong.yaml --device cuda --no-wandb
python train.py --config configs/kaggle_vilt.yaml --device cuda --no-wandb
```

### Experimental BEiT-3 Route / BEiT-3 实验路线

BEiT-3 A completed training at 74.22, below the original 75.00 research target. The B data comparison and C independent training replication have not run. The project pins TorchScale and checks the generic Base checkpoint and SentencePiece model by SHA-256. See the [training protocol](docs/TRAINING_PROTOCOL.md) and [model card](MODEL_CARD.md#recommended-model-beit-3-base-a).

BEiT-3 A 已完成训练，验证成绩为 74.22，低于原定 75.00 的研究目标。B 组数据对照与 C 组独立训练复现尚未执行。本项目固定 TorchScale 版本，并校验通用 Base 权重及 SentencePiece 文件的 SHA-256。见[训练协议](docs/TRAINING_PROTOCOL.md)和[模型卡](MODEL_CARD.md#recommended-model-beit-3-base-a)。

Install the optional dependencies and run the two-GPU capacity and save/resume gates before a full run:

```bash
python -m pip install -e ".[beit3]"
torchrun --standalone --nproc_per_node=2 scripts/benchmark_beit3_batch.py \
  --output /kaggle/working/beit3_batch_benchmark.json
torchrun --standalone --nproc_per_node=2 scripts/smoke_beit3_distributed.py \
  --output-dir /kaggle/working
```

The Kaggle runner and notebook measure per-GPU batch sizes 1, 2, 4, and 8, then automatically write `runtime_config.yaml` with the fastest safe choice while preserving global batch 128. Resume sessions reuse this config and benchmark report. Before full training, the smoke gate loads real pretrained weights, performs two DDP updates, checks cross-GPU synchronization, and round-trips a resumable checkpoint; after full-data validation, an isolated 128-example run exercises the real VQA data path. A throughput-based estimate then records approximate epoch time and Kaggle session count. These estimates are planning aids, not guarantees. The local machine has no CUDA device, so the GPU gates must be run on Kaggle and are not represented as locally passed.

Kaggle runner 和 notebook 会测量每卡 batch 1、2、4、8，并自动生成 `runtime_config.yaml`，选择最快且满足显存余量的配置，同时保持全局 batch 128；续训会复用这份配置和 benchmark 报告。全量训练前，硬件 smoke 会加载真实预训练权重、完成两次 DDP 更新、检查跨卡同步，并实际保存和恢复续训 checkpoint；完整数据校验后再用隔离的 128 样本训练检查真实 VQA 数据流程，随后按实测吞吐估算每轮耗时和 Kaggle 会话数。耗时只是规划参考，不是承诺。本机没有 CUDA，因此 GPU 门槛必须在 Kaggle 执行，当前不能称为本地已通过。

Three isolated configurations are provided: A uses VQA v2 only (seed 42), B adds only screened Visual Genome QA, and C independently repeats the better of A/B with seed 123. Use the maintained Kaggle runner for B so it downloads, filters, fingerprints, and packages Visual Genome inputs before training. Never point the run at VQA validation answers. Full commands and resume behavior are documented in [Kaggle Training](docs/KAGGLE.md).

提供三份互相隔离的配置：A 仅使用 VQA v2（seed 42）；B 额外使用经筛选的 Visual Genome QA；C 使用 seed 123 独立复现 A/B 中较优方案。B 应通过维护中的 Kaggle runner 启动，由其在训练前下载、筛选并记录 Visual Genome 输入指纹。禁止将 VQA 验证答案用于训练。完整命令与续训说明见 [Kaggle 训练文档](docs/KAGGLE.md)。

Default training config / 默认训练配置：

```yaml
device: cuda
answer_vocab_size: 3000
max_train_samples: null
max_val_samples: null
batch_size: 32
epochs: 10
use_amp: true
num_workers: 4
```

Checkpoint output / 权重输出：

```text
checkpoints/best.pt
checkpoints/latest.pt
```

Training artifacts / 训练产物：

```text
checkpoints/training_history.csv
checkpoints/training_curves.png
checkpoints/run_metadata.json
checkpoints/run_summary.json
```

The best checkpoint is selected by validation `vqa_score`; `latest.pt` is written every epoch for interruption-safe continuation. The ViLT recipe warms up per optimizer step and then reduces parameter-group learning rates when validation VQA plateaus.

默认按验证集 `vqa_score` 选择最佳权重；每个 epoch 都保存 `latest.pt`，用于中断后继续训练。ViLT 配置按 optimizer step 预热，随后在验证 VQA 停滞时降低各参数组学习率。

Kaggle runs use local artifacts for experiment tracking by default: `training_history.csv`,
`training_curves.png`, `run_metadata.json`, and `run_summary.json`.

Kaggle 训练默认使用本地产物记录实验：`training_history.csv`、`training_curves.png`、
`run_metadata.json` 和 `run_summary.json`。

W&B integration remains available as an optional dependency for custom runs, but the maintained Kaggle workflow does not require W&B credentials and currently runs with `--no-wandb`.

W&B 仍作为自定义实验的可选依赖保留，但维护中的 Kaggle 流程不需要 W&B 凭据，当前固定使用 `--no-wandb`。

Resume a ViLT format-v3 run / 继续 ViLT format-v3 训练：

```bash
python train.py \
  --config configs/kaggle_vilt.yaml \
  --resume checkpoints/latest.pt \
  --epochs 10
```

See [Kaggle Training / Kaggle 训练](docs/KAGGLE.md) for read-only Dataset mounts, working-directory outputs, and notebook execution. The recommended experiment order and promotion criterion are defined in [Training Protocol / 训练协议](docs/TRAINING_PROTOCOL.md).

For a fast smoke test / 快速连通性测试：

```bash
python train.py --config configs/smoke_train.yaml
python train.py --config configs/smoke_vilt.yaml
```

## Evaluation / 模型评估

```bash
python evaluate.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/best.pt \
  --predictions-output outputs/val_predictions.json
```

Evaluation reports per-example multilabel loss, hard Top-1 accuracy, VQA soft score, and Top-5 VQA score.

评估输出按样本归一化的多标签 loss、硬标签 Top-1 准确率、VQA soft score 和 Top-5 VQA score，并可为完整验证集导出官方提交格式的预测 JSON。内部指标只统计答案在当前词表中的样本。

Run the official VQA v2 validation protocol / 运行官方 VQA v2 验证协议：

```bash
git clone --depth 1 https://github.com/GT-Vision-Lab/VQA.git /tmp/VQA
python scripts/prepare_official_vqa_toolkit.py --toolkit-root /tmp/VQA
python scripts/run_official_vqa_eval.py \
  --toolkit-root /tmp/VQA \
  --questions data/vqa/v2_OpenEnded_mscoco_val2014_questions.json \
  --annotations data/vqa/v2_mscoco_val2014_annotations.json \
  --predictions outputs/val_predictions.json
```

## Quick Demo / 快速演示

Run an offline model-variant comparison / 运行离线模型变体对比：

```bash
python scripts/run_model_comparison.py --config configs/demo_comparison.yaml
```

Run toy error analysis / 运行玩具错误分析：

```bash
python scripts/run_error_analysis.py --predictions examples/toy_vqa_demo/toy_predictions.jsonl
```

The generated reports are written under `outputs/`. These toy outputs validate the workflow and are not real benchmark results.

生成的报告会写入 `outputs/`。这些玩具输出用于验证流程，不是正式 benchmark 结果。

## Command-Line Inference / 命令行推理

```bash
python infer.py ^
  --config configs/default.yaml ^
  --checkpoint checkpoints/best.pt ^
  --image data/vqa/val2014/COCO_val2014_000000000042.jpg ^
  --question "What is in the image?" ^
  --topk 5
```

macOS/Linux:

```bash
python infer.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/best.pt \
  --image data/vqa/val2014/COCO_val2014_000000000042.jpg \
  --question "What is in the image?" \
  --topk 5
```

## VQA Studio for macOS / 原生 macOS 应用

VQA Studio is a SwiftUI app that keeps the model loaded in a local Python worker. It manages an image library, keeps question drafts and history, and exports conversations. It requires macOS 14+, a compatible Swift toolchain, an installed project Python environment, and a trusted checkpoint.

VQA Studio 使用 SwiftUI，通过本地 Python 进程复用模型，支持图片管理、问题草稿、问答历史和会话导出。需要 macOS 14+、兼容的 Swift 工具链、已安装项目依赖的 Python 环境和可信权重。

```sh
python scripts/build_macos_app.py --python /path/to/project-env/bin/python
open "VQA Studio.app"
```

See the [desktop build and settings guide](macos/README.md). The local build does not bundle Python, model weights or datasets. / 见[桌面应用构建与配置指南](macos/README.md)。本地构建不包含 Python、权重或数据集。

## Web Demo / Web 演示

```bash
python demo.py --config configs/default.yaml --checkpoint checkpoints/best.pt
```

Open / 打开：

```text
http://127.0.0.1:8877
```

Useful options / 常用参数：

```bash
python demo.py --server-port 8877 --inbrowser
python demo.py --offline
python demo.py --share
```

`--offline` only uses locally cached Hugging Face files. Do not use it if the model tokenizer has not been cached yet.

`--offline` 只读取本地 Hugging Face 缓存；如果 tokenizer 尚未缓存，请不要使用该参数。

## Runtime Artifacts / 运行产物

The following paths are runtime artifacts and should not be committed:

以下路径属于运行产物，不应提交：

```text
data/
checkpoints/
outputs/
*.pt
*.pth
*.ckpt
```

## Documentation / 文档

- [Usage Guide / 使用指南](docs/USAGE.md)
- [Architecture / 架构说明](docs/ARCHITECTURE.md)
- [Experiment Report / 实验报告](docs/EXPERIMENT_REPORT.md)
- [Official VQA Evaluation / 官方 VQA 评测](docs/evaluation/v0.3.0-official-vqa.md)
- [Training Protocol / 训练协议](docs/TRAINING_PROTOCOL.md)
- [Distributed Training / 单卡与多卡训练](docs/DISTRIBUTED_TRAINING.md)
- [Kaggle Training / Kaggle 训练](docs/KAGGLE.md)
- [AutoDL Continuation / AutoDL 续训](autodl/README.md)
- [Troubleshooting / 故障排查](docs/TROUBLESHOOTING.md)
- [Toy Demo / 玩具演示](examples/toy_vqa_demo/README.md)
- [Model Card / 模型说明](MODEL_CARD.md)
- [Changelog / 变更记录](CHANGELOG.md)
- [Contributing / 贡献指南](CONTRIBUTING.md)
- [Security Policy / 安全政策](SECURITY.md)
- [Citation / 引用元数据](CITATION.cff)
- [v0.3.0 Release Notes / v0.3.0 发布说明](docs/releases/v0.3.0.md)
- [v0.2.0 Release Notes / v0.2.0 发布说明](docs/releases/v0.2.0.md)

## Development / 开发

Run tests / 运行测试：

```bash
python -m pytest -q
```

Run lint and package checks / 运行代码与打包检查：

```bash
python -m ruff check .
python -m build
```

Run syntax checks / 语法检查：

```bash
python -m compileall train.py evaluate.py infer.py demo.py vqa_project
```

## License / 许可证

This project is released under the MIT License. See [LICENSE](LICENSE).

本项目采用 MIT License 开源，详见 [LICENSE](LICENSE)。

## Notes / 说明

This repository implements a compact VQA classification pipeline for practical training, controlled evaluation, and local demonstration. Toy reports are not benchmarks. The reported BEiT-3 `74.22` and ViLT `68.42` are public validation results, not test-dev/test-standard leaderboard submissions. Full training requires large datasets and suitable GPU resources. This is not a reproduction of large-scale generative vision-language models such as BLIP, Flamingo, or LLaVA.

本工程实现的是一个面向实际训练、受控评估和本地演示的紧凑型 VQA 分类管线。玩具报告不是 benchmark。BEiT-3 的 `74.22` 和 ViLT 的 `68.42` 都是公开验证集结果，不是 test-dev/test-standard 榜单提交成绩。全量训练需要大规模数据集和合适的 GPU 资源。本工程并非 BLIP、Flamingo、LLaVA 等大规模生成式视觉语言模型的复现。

## Hugging Face publishing / 自动发布

See [Publishing guide / 发布说明](HF-PUBLISH.md) for the reviewed artifact and demo publication workflow.

## Documentation source / 文档统一来源

Edit `docs/project-docs.json` for shared facts and `docs/readme-templates/` for platform-specific wording; run `python scripts/render_project_docs.py` to regenerate the documents. The Docs workflow validates and commits generated Markdown on main. Model CD is connected. The GPU Space is pending free-hosting availability; its workflow badge may represent a preflight rather than a live app.

共同事实更新 `docs/project-docs.json`，平台专属文案修改 `docs/readme-templates/`，执行上述渲染命令生成文档。主分支 Docs 工作流可自动更新生成文档；模型权重已接通 HF CD；GPU Space 尚待免费托管名额，演示徽章仅代表工作流预检，非在线运行状态。

[Documentation source / 文档统一来源](docs/DOCUMENTATION_SOURCE.md)
