## Reviewed inference artifacts

The original inference-only GitHub release ZIP is verified against its pinned SHA256 and every approved member. Only known safe checkpoint fields and 497 tensor parameters are admitted.

The immutable source inventory is in `release.json`. The workflow emits SHA256SUMS for the staged package and verifies all files by fresh Hub download after publishing is explicitly enabled. No original GitHub release asset is deleted.
