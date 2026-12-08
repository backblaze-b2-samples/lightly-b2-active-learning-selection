# Walkthrough

The whole selection loop, one command at a time, from a fresh clone: upload a pool of 200
unlabeled images to B2, embed it, select 10 images to label, report class coverage, run a
second round, check what was written, and clean up. It takes about 5 minutes on an Apple M4
Max (MPS); on CPU, training takes several minutes longer.

Every B2 command runs inside a test run prefix, `lightly-b2-active-learning-selection/<nonce>/`,
so the last step can delete exactly what the walkthrough wrote. Progress lines go to stderr
and repeat every 2 seconds with the elapsed time; most are left out of the expected results
below. Counts and keys are from a real run; class coverage can differ by a class or so on
your machine (training is not bit-identical across devices).

## 1. Set up

```bash
git clone https://github.com/backblaze-b2-samples/lightly-b2-active-learning-selection.git
cd lightly-b2-active-learning-selection
make setup
cp .env.example .env   # then fill in your B2 values
examples/fetch.sh
```

`examples/fetch.sh` downloads EuroSAT once (about 95 MB, SHA-256 checked) and builds the
walkthrough inputs: 200 satellite tiles balanced across 10 land-use classes (seed 0), with
neutral names, and a separate labels file that only the report reads.

Expected: `make setup` ends without errors. The fetch script prints download progress the
first time, then:

```text
prepare pool: 200/200 images (100%) done [0s]
prepare: 200 images (seed 0) in examples/eurosat-200/images, check-set labels in examples/eurosat-200/labels.csv
fetch: inputs in examples/eurosat-200/images/ (200 images), labels in examples/eurosat-200/labels.csv
```

## 2. Pick a run nonce

```bash
export NONCE=$(date -u +%Y%m%dT%H%M%SZ)-walk
```

Every command below passes `--nonce "$NONCE"`, so they all work in one run prefix and record
what they write in one local ledger. Use a new nonce for each walkthrough.

Expected: no output. In the results below, `<nonce>` stands for your value.

## 3. Upload the pool

```bash
uv run lightly-b2-select upload --nonce "$NONCE" --source examples/eurosat-200/images --collection eurosat
```

Expected: the first line appears at once, then upload progress, then:

```text
starting: loading PyTorch
upload pool: starting (200 images)
upload pool: 200/200 images (100%) done [13s]
upload: 200 images written to pool/eurosat/
```

## 4. Embed the pool

```bash
uv run lightly-b2-select embed --nonce "$NONCE" --collection eurosat --epochs 100 --batch-size 64
```

This downloads the pool, trains a SimCLR model from scratch on it (no pretrained weights),
uploads the checkpoint, and writes one embedding per image. A pool of a few hundred images
needs more epochs than the default 30. EuroSAT uses the default `--orientation free`. For
your own images with a fixed up direction, add `--orientation upright`.

Expected: each phase starts with a line naming its size, training shows epoch, batch and loss,
and the run ends with:

```text
train: SimCLR from scratch on 200 images, device mps
train SimCLR: starting (100 epochs)
train SimCLR: 100/100 epochs (100%) done [32s]
upload embeddings/eurosat/simclr-resnet18/checkpoint.pt: starting (46.1 MB)
upload embeddings/eurosat/simclr-resnet18/checkpoint.pt: 46.1/46.1 MB (100%) done [12s]
embed: starting (1600 image views)
embed: 1600/1600 image views (100%) done [0s]
write shards: 1/1 shards (100%) done [1s]
embed: 200 embeddings in 1 shard(s)
```

The device is `cpu` or `cuda` on machines without Apple silicon.

## 5. Select the first round

```bash
uv run lightly-b2-select select --nonce "$NONCE" --collection eurosat --round round-001 --budget 10
```

Expected:

```text
select: starting: reads the embeddings, picks the subset by farthest-point sampling, writes subset.parquet and manifest.json
select: farthest-point sampling: 10 picks from 200 candidates
select: 10 of 200 candidate images (0 already selected in earlier rounds)
select: done [9s]
select: wrote selected/eurosat/round-001/subset.parquet and manifest.json (links are in the manifest, never printed)
```

`manifest.json` in B2 holds a download link per selected image for your labelers; the links
are never printed.

## 6. Report class coverage

```bash
uv run lightly-b2-select report --nonce "$NONCE" --collection eurosat --round round-001 --labels examples/eurosat-200/labels.csv
```

Expected: the report announces its random baseline, writes `reports/round-001.json` and prints
(your class counts can differ by one or so):

```text
report: random baseline: 1000 trials of 10 images from 200 labeled candidates
selection report: collection eurosat, round round-001, model simclr-resnet18
  pool size:               200 images (200 not selected in earlier rounds)
  subset size:             10 images
  labeled check set:       200 images, 10 classes
  classes covered (FPS):   8 of 10
  classes covered (random): mean 6.617 (std 0.976, min 3, max 9, 1000 seeded subsets of the same size)
  random subsets below FPS: 83.4%
```

## 7. Run a second round

```bash
uv run lightly-b2-select select --nonce "$NONCE" --collection eurosat --round round-002 --budget 10
uv run lightly-b2-select report --nonce "$NONCE" --collection eurosat --round round-002 --labels examples/eurosat-200/labels.csv
```

Expected: the second round never re-selects the 10 images of round 1:

```text
select: farthest-point sampling: 10 picks from 190 candidates
select: 10 of 190 candidate images (10 already selected in earlier rounds)
select: wrote selected/eurosat/round-002/subset.parquet and manifest.json (links are in the manifest, never printed)
report: random baseline: 1000 trials of 10 images from 190 labeled candidates
selection report: collection eurosat, round round-002, model simclr-resnet18
  pool size:               200 images (190 not selected in earlier rounds)
  subset size:             10 images
  labeled check set:       190 images, 10 classes
```

followed by the round's class-coverage lines, in the same format as step 6.

## 8. Verify what the run wrote

```bash
uv run lightly-b2-select verify --nonce "$NONCE"
```

Expected: every object is read back and compared with the run's ledger:

```text
read back: 209/209 objects (100%) done [5s]
verify: 209 objects read back; 209 match the run ledger in size and SHA-256, 0 differ (--all lists every object)
verify: list_objects_v2 shows 209 objects under the run prefix, 0 not in the ledger
verify: list_object_versions shows 209 versions and 0 delete markers under the run prefix; 0 versions not in the ledger, 0 ledger versions missing
```

The 209 objects are 200 pool images, the checkpoint, 1 embedding shard, `index.json`, and per
round `subset.parquet`, `manifest.json` and `reports/<round>.json`.

## 9. Clean up

```bash
uv run lightly-b2-select cleanup --nonce "$NONCE"
```

Expected:

```text
cleanup: deleted 209 object versions this run wrote; left under the run prefix: 0 versions, 0 delete markers, 0 objects
```

The downloaded inputs stay in `examples/eurosat-200/` and the EuroSAT archive in `.local/`;
delete them to reclaim the space.
