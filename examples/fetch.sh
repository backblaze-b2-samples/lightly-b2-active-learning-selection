#!/usr/bin/env bash
# Downloads the walkthrough inputs: 200 EuroSAT RGB tiles (MIT, see THIRD_PARTY_NOTICES.md),
# balanced across the 10 classes with a fixed seed, plus their labels as a separate CSV.
# EuroSAT is not committed here: its MIT license is outside this repo's media allowlist.
# Reuses `prepare-eurosat`: the pinned archive (about 95 MB, SHA-256 checked, downloaded once
# into .local/datasets/) and the deterministic pool builder. Run `make setup` first.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=examples/eurosat-200
echo "fetch: building $OUT (200 tiles, seed 0); the first run downloads EuroSAT (about 95 MB)" >&2
uv run --frozen lightly-b2-select prepare-eurosat --images 200 --seed 0 --out "$OUT"
echo "fetch: inputs in $OUT/images/ (200 images), labels in $OUT/labels.csv" >&2
