"""Stage original public BEiT-3 release and derive ViLT inference-only export."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

ALLOWED = {
    "beit3-base-vqa-v2": (
        "best.pt", "beit3.spm", "manifest.json", "README.md", "LICENSE-code",
        "LICENSE-Microsoft-UniLM.txt", "evaluation-provenance.json", "official_vqa_metrics.json",
    ),
    "vilt-b32-vqa-v2": (
        "best.pt", "manifest.json", "README.md", "LICENSE-code", "LICENSE-Apache-2.0.txt",
        "official_vqa_metrics.json",
    ),
}
REPO = "dongtingshuo/multimodal-vqa"
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(tag, spec, dest):
    name = spec["asset"]
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name.startswith("."):
        raise SystemExit("Invalid release asset")
    if not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]) or not 0 < spec["size"] <= 2_000_000_000:
        raise SystemExit("Invalid source inventory")
    subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
        "--proto", "=https", "--max-filesize", str(spec["size"]), "--output", str(dest),
        f"https://github.com/{REPO}/releases/download/{tag}/{name}",
    ], check=True)
    if dest.stat().st_size != spec["size"] or sha(dest) != spec["sha256"]:
        raise SystemExit(f"Integrity mismatch: {name}")


def export_vilt(source, destination, manifest):
    # TorchVersion belongs to PyTorch itself; no arbitrary pickle globals are permitted.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        original = torch.load(source, map_location="cpu", weights_only=True)
    state = original["model_state"]
    if len(state) != manifest["model_tensor_count"] or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise SystemExit("Unexpected source tensor inventory")
    data_cfg = original["config"]["data"]
    model_cfg = original["config"]["model"]
    model_fields = (
        "name", "pretrained_model_name", "gradient_checkpointing", "trainable_layers",
        "freeze_backbones", "dropout", "hidden_dim", "num_attention_heads", "text_model_name", "pretrained_cnn",
    )
    data_fields = ("answer_vocab_size", "image_size", "max_question_length", "processor_name", "answer_normalization")
    export = {
        "format_version": original["format_version"],
        "model_state": {k: v.detach().contiguous().clone() for k, v in state.items()},
        "epoch": original["epoch"],
        "metrics": original["metrics"],
        "config": {
            "model": {k: model_cfg[k] for k in model_fields if k in model_cfg},
            "data": {k: data_cfg[k] for k in data_fields if k in data_cfg},
        },
        "idx_to_answer": original["idx_to_answer"],
        "answer_vocab_normalization": original.get("answer_vocab_normalization", "legacy"),
        "metadata": {
            "artifact_type": "inference_only",
            "release": manifest["tag"],
            "source_checkpoint_sha256": manifest["source"]["sha256"],
        },
    }
    torch.save(export, destination)
    restored = torch.load(destination, map_location="cpu", weights_only=True)
    if set(restored) != set(export) or set(restored["model_state"]) != set(state):
        raise SystemExit("Unexpected inference export structure")
    if any(not torch.equal(restored["model_state"][k], state[k]) for k in state):
        raise SystemExit("Tensor round trip failed")


def main():
    manifest_path, slug, output = sys.argv[1:]
    manifest = json.loads(Path(manifest_path).read_text())
    if slug not in ALLOWED or os.getenv("GITHUB_REPOSITORY") != REPO:
        raise SystemExit("Unexpected publishing resource")
    if manifest.get("inference_only_verified") is not True or manifest.get("redistribution_reviewed") is not True:
        raise SystemExit("Missing review attestations")
    tag = manifest["tag"]
    out = Path(output)
    out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as temporary:
        original = Path(temporary) / "source"
        download(tag, manifest["source"], original)
        if slug == "beit3-base-vqa-v2":
            if tag != "beit3-a-v1":
                raise SystemExit("Unexpected BEiT-3 source")
            names = ("best.pt", "beit3.spm", "manifest.json")
            with zipfile.ZipFile(original) as archive:
                expected = {f"beit3-a-vqa-v2/{name}" for name in names}
                if set(archive.namelist()) != expected:
                    raise SystemExit("Unexpected release archive members")
                for name in names:
                    member = f"beit3-a-vqa-v2/{name}"
                    spec = manifest["members"][name]
                    if archive.getinfo(member).file_size != spec["size"]:
                        raise SystemExit("Mismatch in archive member size")
                    with archive.open(member) as src, (out / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if sha(out / name) != spec["sha256"]:
                        raise SystemExit("Mismatch in archive member digest")
            state = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            keys = {"format_version", "model_state", "epoch", "metrics", "config", "idx_to_answer",
                    "answer_vocab_normalization", "metadata"}
            if set(state) != keys or len(state["model_state"]) != manifest["model_tensor_count"]:
                raise SystemExit("Unexpected BEiT-3 inference state")
            if not all(isinstance(t, torch.Tensor) for t in state["model_state"].values()):
                raise SystemExit("Unexpected non-tensor parameters")
            download(tag, manifest["license"], out / "LICENSE-Microsoft-UniLM.txt")
            for source, dest in {
                "beit3-a-official-vqa-provenance.json": "evaluation-provenance.json",
                "beit3-a-official-vqa-metrics.json": "official_vqa_metrics.json",
            }.items():
                shutil.copyfile(ROOT / "docs/evaluation" / source, out / dest)
        else:
            if tag != "v0.3.0":
                raise SystemExit("Unexpected ViLT source")
            export_vilt(original, out / "best.pt", manifest)
            shutil.copyfile(ROOT / "hf-models" / slug / "LICENSE-Apache-2.0.txt", out / "LICENSE-Apache-2.0.txt")
            download(tag, manifest["metrics"], out / "official_vqa_metrics.json")
            (out / "manifest.json").write_text(json.dumps({
                "release": tag, "purpose": "inference_only", "source": manifest["source"],
                "model_tensor_count": manifest["model_tensor_count"],
                "weights_validation": "Source tensors compared bit-for-bit to safely loaded inference export.",
                "exported_checkpoint_sha256": sha(out / "best.pt"),
                "upstream": "https://huggingface.co/dandelin/vilt-b32-mlm-itm",
                "processor": "https://huggingface.co/dandelin/vilt-b32-finetuned-vqa",
                "licensing": "See license files, upstream notices and README for training data restrictions.",
            }, indent=2) + "\n")
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE-code")
    shutil.copyfile(ROOT / "docs/generated/hf-models" / slug / "README.md", out / "README.md")
    if set(p.name for p in out.iterdir()) != set(ALLOWED[slug]):
        raise SystemExit("Unexpected staged file inventory")
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha(out / name)}  {name}\n" for name in ALLOWED[slug]))
    print("Verified inference-only export and exact staged inventory.")


if __name__ == "__main__":
    main()
