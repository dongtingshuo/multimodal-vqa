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
# BEiT-3 Base A for VQA v2 / 多模态视觉问答

[![GitHub CI](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml/badge.svg)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml) [![Documentation validation](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml/badge.svg)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml)

A fixed-vocabulary English visual question answering model; the recommended checkpoint of [Multimodal VQA and VQA Studio](https://github.com/dongtingshuo/multimodal-vqa).

本模型为英文固定词表视觉问答研究模型，采用 BEiT-3 Base 和 VQA 分类头。

| Evaluation (public VQA v2 validation) | Value |
|---|---:|
| Official protocol score / 官方协议验证分数 | 74.22 |
| Full validation questions / 完整验证题目 | 214,354 |
| Hard accuracy (internal) | 0.6667 |
| Internal VQA score | 0.7546 |
| Internal vocabulary-covered samples | 210,834 |

Results are from two matching official-toolkit runs of the same epoch-9 selected checkpoint, not independent training replications, not hidden-test leaderboard scores. ViLT fallback scored 68.42. / 同一模型两次复评一致，并非独立随机种子复现，亦非隐藏测试集成绩；备选 ViLT 分数 68.42。

## Inference / 推理
Use the reviewed inference-only `best.pt` and `beit3.spm` together. The source release is [beit3-a-v1](https://github.com/dongtingshuo/multimodal-vqa/releases/tag/beit3-a-v1). Use the project's Python inference and `.[beit3]` extras rather than assuming compatibility with Transformers `pipeline`. The model uses 480×480 images and the Top-5000 VQA training answer vocabulary. Consult [the model documentation](https://github.com/dongtingshuo/multimodal-vqa/blob/main/MODEL_CARD.md).

使用仓库原生推理入口与可选依赖，并将 `best.pt` 与 `beit3.spm` 放在一起；不是自由文本生成模型。

## Scope and licensing / 范围与许可
MIT applies to project code and upstream Microsoft implementation as documented, not automatically to every dependency, checkpoint or training dataset. Review the included `LICENSE-code`, `LICENSE-Microsoft-UniLM.txt`, `manifest.json`, provenance and official evaluation files before redistribution. VQA v2 annotations and COCO images retain their respective terms. Research and demo use only; not intended for safety-critical decisions. / 本卡不声明所有上游权重或训练数据均为 MIT；请按各自许可和权重清单使用。
