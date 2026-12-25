---
license: other
language:
- en
pipeline_tag: visual-question-answering
tags:
- pytorch
- vqa
- computer-vision
---
# ViLT B32 for VQA v2 / 视觉问答备选模型

[![GitHub CI](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml/badge.svg)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml) [![Documentation validation](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml/badge.svg)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml)

Fixed-vocabulary English VQA model from [Multimodal VQA and VQA Studio](https://github.com/dongtingshuo/multimodal-vqa), using ViLT and a Top-3000 classifier. / 英文固定答案词表视觉问答分类模型。

| Evaluation | Value |
|---|---:|
| Official VQA v2 public validation / 官方协议验证分数 | 68.42 |
| Full validation questions | 214,354 |
| Hard accuracy (internal) | 0.6126 |
| Internal VQA score | 0.7101 |
| Internal vocabulary-covered samples | 209,608 |

The selected checkpoint is epoch 5; training stopped at epoch 7. This is an official-protocol local validation result, not a hidden test submission. BEiT-3 is the recommended model (74.22). / 第 5 轮最佳权重，非隐藏测试集成绩；首选 BEiT-3 分数 74.22。

## Inference / 推理
The inference export is derived from [v0.3.0](https://github.com/dongtingshuo/multimodal-vqa/releases/tag/v0.3.0) rather than republishing the full optimizer/resume checkpoint. Load `best.pt` with the repository's inference code and the documented ViLT backbone and processor assets. See [MODEL_CARD.md](https://github.com/dongtingshuo/multimodal-vqa/blob/main/MODEL_CARD.md). / 使用仓库推理入口及文档注明的 ViLT backbone 与 processor，不包含完整训练恢复状态。

## Scope and licensing / 范围与许可
Project code is MIT; upstream ViLT model/processor terms and Apache license notice are documented separately. Refer to `LICENSE-code`, `LICENSE-Apache-2.0.txt` and `manifest.json`. Inference is limited to the normalized answer vocabulary and intended for research/demo purposes, not safety-critical decisions. / 请遵守各项上游模型和数据许可，而非将所有内容视作同一许可证。
