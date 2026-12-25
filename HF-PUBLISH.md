# Hugging Face 发布 / Publishing

GitHub holds source, tests, and evaluation records. HF holds only approved inference artifacts, Gold dataset files, or the reviewed demo. No job uploads training states, raw histories, or private materials. / GitHub 保存源代码、测试与评估记录；HF 仅发布已审核的推理产物、Gold 数据发布包或演示。

| GitHub | HF | Trusted Publisher workflow |
|---|---|---|
| multimodal-vqa | TingshuoDong/beit3-base-vqa-v2 | publish-hf-beit3-base-vqa-v2.yml |
| multimodal-vqa | TingshuoDong/vilt-b32-vqa-v2 | publish-hf-vilt-b32-vqa-v2.yml |
| multimodal-vqa | spaces/TingshuoDong/vqa-studio | publish-hf-space.yml |

Set HF Trusted Publisher claims to your GitHub repository, branch main, and the workflow filename above. Configure the target-specific GitHub repository variable named in the workflow only after reviewing the staged files and running the workflow manually with that variable unset. Manual dispatch validates only if the variable is unset. Once enabled, file changes on main publish only the staged allowlisted files and verify fresh downloads. No token storage or remote deletions. / 设置对应 Trusted Publisher（GitHub 仓库、main 分支、工作流文件名），先不设变量执行仅校验的手动工作流，然后仅为通过验收的目标打开其工作流声明的 GitHub 仓库变量。主分支限定文件更新自动同步；不保存令牌、不删除远端文件。

**Not yet fully activated / 尚未完整启用：** this guide and gated workflow do not imply production deployment. Prepare and test the exact staged sources or inference-release manifest prior to activation.

Model releases require a reviewed inference-only release manifest under hf-models/<slug>/release.json; stage_hf_model.py rejects missing, unexpected, or mismatched assets. Keep the old GitHub release URLs until the uploaded HF files are public, byte-verified, and actually usable. Original training-resume checkpoints remain separately backed up; do not delete them in CD. / 模型需经审核且只包含推理权重的 Release 清单。公开可下载、逐字节校验及实际推理验证完成前，不修改旧链接、不删除原权重。

Official docs: https://huggingface.co/docs/hub/trusted-publishers
