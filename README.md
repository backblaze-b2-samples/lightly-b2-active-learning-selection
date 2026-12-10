# Active learning image selection with Lightly and Backblaze B2: choose which images to label

Choose which images to label first from a large unlabeled image pool. This Python CLI computes
self-supervised image embeddings with the open-source [Lightly](https://github.com/lightly-ai/lightly)
library on your local GPU, picks the most diverse subset with farthest-point sampling, and hands
labelers a manifest of download links. The pool, the embeddings and every selection round live in
[Backblaze B2 Cloud Storage](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-lightly-active-learning-selection) through boto3 and the S3-compatible API.

Teams that collect camera frames from robots, vehicles or inspection lines end up with far more
images than they can label. Upload a folder of supported unlabeled images to B2, embed it with
the orientation mode that fits your images, then select a diverse subset to label and repeat.
The demo uses EuroSAT satellite tiles
because they come with class labels, which lets the sample measure how many classes a selection
covers.

## Quick start

You need a Backblaze B2 bucket and an application key for it with the `listFiles`, `readFiles`,
`writeFiles` and `deleteFiles` capabilities (cleanup deletes object versions and lists them to
confirm), plus [uv](https://docs.astral.sh/uv/) and `make`. An Apple silicon Mac (MPS) or an NVIDIA GPU (CUDA) is used when present; otherwise
everything runs on CPU, much slower (see the timings below; `DEVICE=cpu` forces it).

```bash
git clone https://github.com/backblaze-b2-samples/lightly-b2-active-learning-selection.git
cd lightly-b2-active-learning-selection
make setup
cp .env.example .env   # then fill in your B2 values
make demo
```

Step by step, with the test inputs `examples/fetch.sh` downloads: [docs/walkthrough.md](docs/walkthrough.md).

`make demo` downloads EuroSAT once (about 95 MB, SHA-256 checked), uploads a balanced pool of
3,000 tiles to your bucket, trains the embedding model, selects 10 images, checks everything it
wrote, prints the report, and deletes what it wrote. The demo writes under
`lightly-b2-active-learning-selection/<nonce>/` in the bucket named by `B2_BUCKET_NAME`.

### Install the command

To call `lightly-b2-select` from any directory, install it globally with uv:

```bash
uv tool install git+https://github.com/backblaze-b2-samples/lightly-b2-active-learning-selection
lightly-b2-select --help
```

To try it without installing, use
`uvx --from git+https://github.com/backblaze-b2-samples/lightly-b2-active-learning-selection lightly-b2-select --help`.
From a clone, `make install` installs it in editable mode (`uv tool install --editable .`), and
`uv run lightly-b2-select` runs it without installing. The command reads the `B2_*` environment
variables, and fills any that are unset from a `.env` file in the current directory.
`lightly-b2-select` is a sample, not part of the official B2 command-line tool.

`make test` runs the offline unit tests plus a smaller end-to-end test against your bucket (200
images). `make test-offline` needs no credentials.

Timings measured on an Apple M4 Max: `make test` takes about 1.5 minutes on MPS and about
11 minutes with `DEVICE=cpu` (9.6 of them training); `make demo` takes about 6 to 7 minutes on
MPS. On CPU the demo's training step alone is estimated at about 37 minutes (2 epochs measured,
times 15); a slower CPU takes longer. The first `make test` or `make demo` also downloads EuroSAT
once (about 95 MB; 2 to 4 minutes on our connections), with progress.

## Expected output

From `make demo` on an Apple M4 Max (MPS), about 6 to 7 minutes end to end (the first run also
downloads EuroSAT). `<nonce>` stands for the run's nonce. Progress lines repeat every 2 seconds;
most are trimmed here.

```text
starting: loading PyTorch
starting: loading torchvision [2s]
starting: checking that the run prefix in B2 is unused [4s]
run: nonce <nonce>, 3000 EuroSAT images, budget 10, device mps
upload pool: starting (3000 images)
upload pool: 39/3000 images (1%) [2s]
upload pool: 1525/3000 images (50%) [51s]
upload pool: 2999/3000 images (99%) [102s]
upload pool: 3000/3000 images (100%) done [102s]
list pool: starting
list pool: 2000 objects listed [2s]
list pool: 3000 objects listed done (3000 images) [2s]
download pool: starting (3000 images)
download pool: 174/3000 images (5%) [2s]
download pool: 1592/3000 images (53%) [14s]
download pool: 3000/3000 images (100%) done [26s]
decode pool: starting (3000 images)
decode pool: 3000/3000 images (100%) done [0s]
train: SimCLR from scratch on 3000 images, device mps
train SimCLR: starting (30 epochs)
train SimCLR: 0/30 epochs (0%) epoch 1/30 batch 5/11 backward projection_head, loss 6.1518 [2s]
train SimCLR: 16/30 epochs (53%) epoch 17/30 batch 4/11 view 1 forward stem, loss 5.5363 [73s]
train SimCLR: 29/30 epochs (96%) epoch 30/30 batch 10/11 done, loss 5.2554 [136s]
train SimCLR: 30/30 epochs (100%) done [137s]
upload embeddings/eurosat/simclr-resnet18/checkpoint.pt: starting (46.1 MB)
upload embeddings/eurosat/simclr-resnet18/checkpoint.pt: 28.6/46.1 MB (62%) [4s]
upload embeddings/eurosat/simclr-resnet18/checkpoint.pt: 46.1/46.1 MB (100%) done [7s]
embed: starting (24000 image views)
embed: 14080/24000 image views (58%) batch 7/12 [2s]
embed: 24000/24000 image views (100%) done [4s]
write shards: starting (3 shards)
upload embeddings/eurosat/simclr-resnet18/shard-00000.parquet: 0.8/0.8 MB (100%) done [0s]
upload embeddings/eurosat/simclr-resnet18/shard-00001.parquet: 0.8/0.8 MB (100%) done [0s]
upload embeddings/eurosat/simclr-resnet18/shard-00002.parquet: 0.8/0.8 MB (100%) done [0s]
write shards: 3/3 shards (100%) done [1s]
embed: 3000 embeddings in 3 shard(s)
select: starting: reads the embeddings, picks the subset by farthest-point sampling, writes subset.parquet and manifest.json
download embeddings/eurosat/simclr-resnet18/shard-00000.parquet: 0.8/0.8 MB (100%) done [1s]
download embeddings/eurosat/simclr-resnet18/shard-00001.parquet: 0.8/0.8 MB (100%) done [0s]
download embeddings/eurosat/simclr-resnet18/shard-00002.parquet: 0.8/0.8 MB (100%) done [0s]
select: listing earlier rounds [2s]
select: farthest-point sampling: 10 picks from 3000 candidates
select: writing manifest.json [10s]
select: 10 of 3000 candidate images (0 already selected in earlier rounds)
select: done [11s]
report: starting: reads the embeddings and the subset, compares class coverage with a random baseline when labels are given, writes the report
download embeddings/eurosat/simclr-resnet18/shard-00000.parquet: 0.8/0.8 MB (100%) done [0s]
download embeddings/eurosat/simclr-resnet18/shard-00001.parquet: 0.8/0.8 MB (100%) done [0s]
download embeddings/eurosat/simclr-resnet18/shard-00002.parquet: 0.8/0.8 MB (100%) done [0s]
report: listing earlier rounds [2s]
report: random baseline: 1000 trials of 10 images from 3000 labeled candidates
report: done [8s]
check links: starting (10 links)
check links: 10/10 links (100%) done [2s]
read back: starting (3008 objects)
download embeddings/eurosat/simclr-resnet18/checkpoint.pt: starting (46.1 MB)
read back: 69/3008 objects (2%) [2s]
download embeddings/eurosat/simclr-resnet18/checkpoint.pt: 46.1/46.1 MB (100%) done [5s]
read back: 1547/3008 objects (51%) [30s]
read back: 3008/3008 objects (100%) done [58s]
verify: 3008 objects read back, bytes and SHA-256 match; 10 manifest links resolve
cleanup: starting
cleanup: listing what this run wrote: 2000 versions listed [2s]
cleanup: listing what this run wrote: 3000 current objects listed [6s]
cleanup: deleting 3008 object versions [12s]
cleanup: deleting: 1800/3008 object versions deleted [14s]
cleanup: listing the run prefix again: 0 versions listed [16s]
cleanup: done [23s]
cleanup: deleted 3008 object versions this run wrote; left under the run prefix: 0 versions, 0 delete markers, 0 objects
selection report: collection eurosat, round round-001, model simclr-resnet18
  pool size:               3000 images (3000 not selected in earlier rounds)
  subset size:             10 images
  labeled check set:       3000 images, 10 classes
  classes covered (FPS):   9 of 10
  classes covered (random): mean 6.488 (std 0.998, min 3, max 9, 1000 seeded subsets of the same size)
  random subsets below FPS: 98.9%
```

The FPS line and the random line are what `reports/<round>.json` records; your numbers can differ
by a class or so (training on MPS, CUDA and CPU is not bit-identical).

## Clean up

`make demo` and `make test` delete exactly the object versions they wrote, using the run's local
ledger (`.local/runs/<nonce>/ledger.jsonl`), then list the run prefix and print how many
versions, delete markers and objects are left (0, 0, 0). A repeated cleanup deletes nothing and
says the recorded versions were already gone. B2 keeps every version of an object, so
a plain delete would only hide it: the ledger records the `VersionId` each upload returns
(including earlier versions of keys a run overwrote), and cleanup deletes exactly those versions.
If B2 ever returned no `VersionId`, that key gets a plain delete and the cleanup line says so.
To keep the objects for a look, then remove them:

```bash
make demo KEEP=1              # prints its nonce
make verify NONCE=<nonce>     # reads every object back; prints mismatches and a summary (ALL=1 lists all)
make cleanup NONCE=<nonce>    # deletes exactly the versions the run wrote
```

Cleanup only ever calls `delete_objects` on (key, version) pairs listed in the ledger, never a
prefix sweep. If a run is interrupted, uploads already in flight finish and are recorded before
cleanup starts, and no new upload begins. An upload cut short before B2 answered has no recorded
`VersionId`: under a test or demo run prefix (unique to its nonce) cleanup deletes the versions at
that exact key; anywhere else it deletes only versions written after the upload attempt started,
never a plain delete that could hide another writer's object, and lists any key it left alone.
The EuroSAT download and local pools stay in `.local/`; delete that folder to reclaim the space.

## Use it on your own images

The B2 commands of `lightly-b2-select` (`upload`, `embed`, `select`, `report`, `verify`, `cleanup`) take `--prefix`
(default: none, so keys start at `pool/`, `embeddings/` and so on) and `--ledger FILE` to record
what they write; `prepare-eurosat` and `demo` do not. `prepare-eurosat --out` must be a new or
empty folder, or a pool that `prepare-eurosat` built itself (its `pool.json` carries the tool's
marker); any other folder is refused untouched, and the pool is built in a fresh temporary folder
beside it. Use `--nonce <nonce>` to continue a run under
`lightly-b2-active-learning-selection/<nonce>/` with the ledger `.local/runs/<nonce>/ledger.jsonl`.
A later `cleanup --nonce <nonce>` removes the versions the run wrote. Only `demo` refuses a
nonce that was already used.

The step commands in order (upload, embed, select, report, a second round, verify, cleanup),
each with its expected result, are in [docs/walkthrough.md](docs/walkthrough.md); for your own
images, pass your folder as `--source` and your own `--collection` name.

`embed` and `demo` accept `--orientation free` (the training default) for images with no fixed
up, such as satellite tiles. It uses vertical flips and 90-degree rotations in training and
averages eight views per image. Use `--orientation upright` for street photos, product photos,
and documents where up matters. It keeps horizontal flips and averages two views per image.

The next round (`--round round-002`) never re-selects images chosen in earlier rounds, where
earlier means a round name that sorts before it (`round-001` before `round-002`); selecting or
reporting `round-001` again after `round-002` exists gives the same baseline as before. After new
frames land in the pool, `embed --reuse-checkpoint` embeds them with the stored model and its
saved orientation. If you pass `--orientation`, it must match the saved mode. Checkpoints
saved before this option use `free`. For pools of a few hundred images, raise `--epochs` (the
200-image test uses `--epochs 100 --batch-size 64`): with the default 30 epochs, one 200-image pool covered 6 classes
against a random mean of 6.6. Run any command with `--help` for its options (`--device`, `--epochs`,
`--expires` for link lifetime, `--pca-dims`).

## How it works

Bucket layout, under the optional prefix:

```text
pool/<collection>/<image>                           unlabeled images
embeddings/<collection>/<model>/checkpoint.pt       SimCLR weights trained on this pool
embeddings/<collection>/<model>/shard-00000.parquet name, key, sha256, embedding (128 floats)
embeddings/<collection>/<model>/index.json          shard list with SHA-256, written last
selected/<collection>/<round>/subset.parquet        rank, name, key, sha256, FPS distance
selected/<collection>/<round>/manifest.json         presigned GET link per selected image
reports/<round>.json                                pool size, subset size, class coverage
```

1. **Pool.** `upload` writes images with `put_object`. `embed` lists the pool with
   `list_objects_v2` and streams every image with `get_object` (32 parallel requests).
2. **Embed.** No pretrained weights: Lightly ships none under a permissive license, so the CLI
   trains a ResNet-18 from scratch on the pool itself with Lightly's SimCLR transform,
   projection head and NT-Xent loss (labels are never used; progress shows epoch, batch and
   loss). Each image is then embedded as the 128-number projection output, averaged over the
   views for its orientation mode. The checkpoint and the Parquet shards go back to B2 with
   `put_object`; `index.json` is written last, so an interrupted run never leaves a half-written
   set that a later step would use.
3. **Select.** This sample's own farthest-point sampling code (`selection.py`, not part of
   Lightly): normalize the embeddings, keep their top 32 principal components, start from the
   most typical image, then repeatedly add the image farthest from everything already chosen.
   Images picked in earlier rounds count as already chosen.
4. **Hand off.** `generate_presigned_url` signs a GET link per selected image (24 hours by
   default, `--expires` up to 7 days) into `manifest.json`. Links are never printed.
5. **Report.** With a labeled check set (`--labels`, a `name,label` CSV), the report compares
   the classes the selection covers with 1,000 seeded random subsets of the same size.
   Without `--labels`, a round whose report already has class coverage is refused, not overwritten.

Every boto3 client is built in `storage.make_s3_client` with the endpoint
`https://s3.<B2_REGION>.backblazeb2.com` and
`Config(user_agent_extra="b2ai-lightly-active-learning-selection", request_checksum_calculation="when_required", response_checksum_validation="when_required")`.
The S3 calls are `list_objects_v2`, `get_object`, `put_object` and `generate_presigned_url`.
Cleanup of test and demo objects also uses `delete_objects` on exact (key, `VersionId`) pairs,
and `list_object_versions` to confirm nothing is left (and, for an upload cut short before its
`VersionId` came back, to find that exact key's versions under the run prefix).

## When to use it

- You have more unlabeled images than labeling budget and want a first batch that spans the
  pool instead of a random draw.
- The pool keeps growing in object storage and several jobs (selection, labeling, training) need
  the same images, embeddings and selections.
- Images are small and roughly fixed-size frames (camera, inspection or overhead tiles), and the
  pool is thousands to tens of thousands of images.

## When not to use it

- You already have a strong pretrained backbone with a license you can use: its embeddings will
  separate classes far better than a model trained from scratch on your pool.
- You need uncertainty-based selection from a model you are training (pick what the model gets
  wrong). This sample selects by diversity only, before any labels exist.
- You want a managed product with a labeling UI: this is a CLI and a reference, not a platform.

## Limits

- **Embedding quality.** A small ResNet-18 trained from scratch for a few hundred steps is far
  weaker than a large pretrained backbone. On the EuroSAT check set, a selection of 10 covered 8
  of 10 classes (200-image test) and 9 of 10 (3,000-image demo) in our runs, against random
  means of 6.6 and 6.5. With budgets of 15 or 20 the gap over random was smaller and
  sometimes zero. Later rounds and other pools can match or fall below random: in an
  independent check, a second 200-image round covered 6 classes against a random mean of 6.5,
  and a different 200-image draw covered 7 against 6.6; in our own experiments, some pool and
  training-seed combinations at budget 15 fell just below the random mean. Treat the number as a check that the loop works, not as a
  benchmark, and do not read it as a labeling-cost saving.
- **Memory.** `embed` holds the whole pool, resized to 64x64, in memory: fine for tens of
  thousands of images, not for millions. Images are resized to a square (`--image-size`).
- **Scale of selection.** Farthest-point sampling costs pool size times budget distance
  computations; fine for these sizes, slow for millions of images and large budgets.
- **Skipped inputs.** Objects over 32 MiB, files Pillow cannot decode, and images above Pillow's
  decompression-bomb pixel limit are skipped with a message.
- **CUDA.** The code selects CUDA when present, but this sample was verified on Apple MPS and
  on CPU only. On Linux, `make setup` installs CPU-only PyTorch wheels (see `pyproject.toml`).
- **Reports** are keyed by round (`reports/<round>.json`), so use distinct round names across
  collections that share a prefix.

## FAQ

**Does it use Lightly's pretrained models or the LightlyOne platform?** No. Lightly's model zoo
weights are not published under a permissive license, so the model is trained from scratch on your
pool. The LightlyOne platform, its Worker and LightlyTrain are not used.

**Are labels used for selection?** No. The EuroSAT class names go to a separate local CSV used
only by `report` to measure class coverage. Pool files get neutral names (`tile-00042.jpg`).

**What if a run is interrupted?** Ctrl-C stops new uploads at once and waits for the ones in
flight, so the ledger records every object version that exists. `select` only reads embeddings
listed in a complete `index.json`, so nothing half-written is used.
- `make demo` cleans up what it wrote before exiting (the cleanup line shows what is left). A demo
  nonce is never reused: if anything is left, run `make cleanup NONCE=<nonce>`, then start a new
  run with `make demo` (no `NONCE`).
- `make test` cleans up the same way; start a new run the same way.
- The step commands (`upload`, `embed`, `select`, `report`): rerun the same command. With
  `--nonce` it continues that run's ledger, so `cleanup --nonce` still removes everything.

**What do the exit codes mean?** 2 usage, 3 configuration (missing env var, bad region),
4 B2 access (credentials, permissions, unreachable endpoint), 5 missing or empty pool or
embeddings, 6 dataset download or checksum, 7 requested device not available, 8 nonce already
used, 9 unsafe checkpoint rejected, 10 read-back mismatch, 130 interrupted.

**Are checkpoints safe to load?** They are loaded with `torch.load(weights_only=True)`, so a
checkpoint carrying pickled code is rejected (exit code 9) instead of executed.

**What comes next?** Two related samples are planned: one that labels the selected subset in a
labeling tool, and one that labels images automatically instead of choosing which ones a person
labels.

## License

MIT, see [LICENSE](LICENSE). Every third-party model component, dataset and dependency, with
its license and source, is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Third-party software and data:

- [Lightly](https://github.com/lightly-ai/lightly) 1.6.1, MIT.
- [PyTorch](https://pytorch.org) and [torchvision](https://github.com/pytorch/vision),
  BSD-3-Clause.
- [pyarrow](https://arrow.apache.org/docs/python/), Apache-2.0.
- [boto3](https://github.com/boto/boto3), Apache-2.0.
- [EuroSAT](https://github.com/phelber/EuroSAT) RGB, MIT, downloaded from
  [Zenodo record 7711810](https://zenodo.org/records/7711810) (`EuroSAT_RGB.zip`, SHA-256
  `b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90`). Not redistributed by
  this repo. Cite: Helber, P., Bischke, B., Dengel, A., Borth, D. "EuroSAT: A Novel Dataset and
  Deep Learning Benchmark for Land Use and Land Cover Classification." IEEE Journal of Selected
  Topics in Applied Earth Observations and Remote Sensing, 2019. EuroSAT is derived from
  Copernicus Sentinel-2 data: contains modified Copernicus Sentinel data (2015-2018).
