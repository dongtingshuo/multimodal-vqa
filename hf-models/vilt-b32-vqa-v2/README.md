## Reviewed inference artifacts

The pinned original inference model checkpoint is safely loaded via weights_only with only PyTorch’s TorchVersion class explicitly allowed. The exporter strips optimizer, scheduler, scaler, RNG and training state, preserves the selected architecture, preprocessing, vocabulary and measured metrics, and checks all 212 tensor values after reload.

The immutable source inventory is in `release.json`. The workflow emits SHA256SUMS for the staged package and verifies all files by fresh Hub download after publishing is explicitly enabled. No original GitHub release asset is deleted.
