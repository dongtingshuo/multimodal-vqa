## Reviewed inference artifacts

Create `release.json` with the exact GitHub release tag and per-artifact SHA256, size, and asset filename. Only an inference package reviewed for redistribution may be referenced. Do not reference the old full training/optimizer checkpoint. Expected Hub files: best.pt, beit3.spm, manifest.json, README.md, LICENSE-code, LICENSE-Microsoft-UniLM.txt, evaluation-provenance.json, official_vqa_metrics.json. The workflow refuses missing or unexpected artifacts.
