---
title: VQA Studio
short_description: Ask image questions with BEiT-3 VQA
sdk: gradio
sdk_version: "6.17.3"
app_file: app.py
license: mit
---
# VQA Studio / 视觉问答演示

[![GitHub CI](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml/badge.svg)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/ci.yml) [![Documentation validation](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml/badge.svg)](https://github.com/dongtingshuo/multimodal-vqa/actions/workflows/docs.yml)

The reviewed Space package is designed for visual question answering with BEiT-3 Base A, which scored 74.22 on 214,354 public VQA v2 validation questions. / 该演示面向英文看图问答；公开验证指标为 74.22，并非现场测试准确率或隐藏测试榜单成绩。

Select a photo and enter an English question to obtain ranked answers. The app is intended for research demonstration using a fixed answer vocabulary; do not use for safety-critical decisions. / 上传图片并输入英文问题，查看候选答案。

[Source project and evaluation record](https://github.com/dongtingshuo/multimodal-vqa). Deployment and activation require the reviewed application source and model assets; this card alone does not indicate a running service.
