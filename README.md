# Active learning image selection with Lightly and Backblaze B2: choose which images to label

Choose which images to label first from a large unlabeled image pool. This Python CLI computes
self-supervised image embeddings with the open-source [Lightly](https://github.com/lightly-ai/lightly)
library on your local GPU, picks the most diverse subset with farthest-point sampling, and hands
labelers a manifest of download links. The pool, the embeddings and every selection round live in
[Backblaze B2 Cloud Storage](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-lightly-active-learning-selection) through boto3 and the S3-compatible API.

Teams that collect camera frames from robots, vehicles or inspection lines end up with far more
images than they can label. The loop here works on any folder of unlabeled images: put the pool in
B2, embed it, select a diverse subset, label it, repeat. The demo uses EuroSAT satellite tiles
because they come with class labels, which lets the sample measure how many classes a selection
covers.

## Quick start

You need a Backblaze B2 bucket and an application key for it, [uv](https://docs.astral.sh/uv/)
and `make`. An Apple silicon Mac (MPS) or an NVIDIA GPU (CUDA) is used when present; otherwise
everything runs on CPU, slower.

```bash
git clone https://github.com/backblaze-b2-samples/lightly-b2-active-learning-selection.git
cd lightly-b2-active-learning-selection
make setup
cp .env.example .env   # then fill in your B2 values
make demo
```

`make demo` downloads EuroSAT once (about 95 MB, SHA-256 checked), uploads a balanced pool of
3,000 tiles to your bucket, trains the embedding model, selects 10 images, checks everything it
wrote, prints the report, and deletes what it wrote. Everything goes under
`create-sample/lightly-b2-active-learning-selection/<nonce>/` in your bucket.

`make test` runs the offline unit tests plus a smaller end-to-end test against your bucket (200
images). `make test-offline` needs no credentials.

## Expected output

From `make demo` on an Apple M4 Max (MPS), about __DEMO_TIME__ end to end. Progress lines repeat
every 2 seconds; most are trimmed here.

```text
__DEMO_OUTPUT__
```

The FPS line and the random line are what `reports/<round>.json` records; your numbers can differ
by a class or so (training on MPS, CUDA and CPU is not bit-identical).

## Clean up

`make demo` and `make test` delete exactly the keys they wrote, using the run's local ledger
(`.local/runs/<nonce>/ledger.jsonl`), and print how many remain (0). To keep the objects for a
look, then remove them:

```bash
make demo KEEP=1              # prints its nonce
make verify NONCE=<nonce>     # reads every object back: size and SHA-256 against the ledger
make cleanup NONCE=<nonce>    # deletes exactly those keys
```

Cleanup only ever calls `delete_objects` on keys listed in the ledger, never a prefix sweep.
The EuroSAT download and local pools stay in `.local/`; delete that folder to reclaim the space.

## Use it on your own images

Every command takes `--prefix` (default: none, so keys start at `pool/`, `embeddings/` and so on)
and `--ledger FILE` to record what it writes.

```bash
uv run lightly-b2-select upload --source ./frames --collection line-3
uv run lightly-b2-select embed --collection line-3
uv run lightly-b2-select select --collection line-3 --round round-001 --budget 200
uv run lightly-b2-select report --collection line-3 --round round-001   # add --labels FILE if you have a labeled check set
```

The next round (`--round round-002`) never re-selects images chosen in earlier rounds. After new
frames land in the pool, `embed --reuse-checkpoint` embeds them with the stored model instead of
training again. Run any command with `--help` for its options (`--device`, `--epochs`,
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
   `list_objects_v2` and streams every image with `get_object` (16 parallel requests).
2. **Embed.** No pretrained weights: Lightly ships none under a permissive license, so the CLI
   trains a ResNet-18 from scratch on the pool itself with Lightly's SimCLR transform,
   projection head and NT-Xent loss (labels are never used; progress shows epoch, batch and
   loss). Each image is then embedded as the 128-number projection output, averaged over its 8
   flips and 90-degree rotations. The checkpoint and the Parquet shards go back to B2 with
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

Every boto3 client is built in `storage.make_s3_client` with the endpoint
`https://s3.<B2_REGION>.backblazeb2.com` and
`Config(user_agent_extra="b2ai-lightly-active-learning-selection", request_checksum_calculation="when_required", response_checksum_validation="when_required")`.
The S3 calls are `list_objects_v2`, `get_object`, `put_object` and `generate_presigned_url`;
cleanup of test and demo objects also uses `delete_objects` on exact keys.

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
  classes in the runs above, against a random mean of about 6.5. With a budget of 15 or 20 the
  gap shrank and was sometimes zero. Treat the number as a check that the loop works, not as a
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

**What if a run is interrupted?** Rerun the same command. Every key is recorded in the ledger
before it is uploaded, so cleanup covers partial uploads, and `select` only reads embeddings
listed in a complete `index.json`. A test or demo nonce is never reused: start a new run without
`NONCE` (or with a new one).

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

MIT, see [LICENSE](LICENSE).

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
