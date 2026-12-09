# AGENTS.md

Canonical instructions for AI coding agents and people working on
`lightly-b2-active-learning-selection`. `CLAUDE.md` only points here.

## What this is

A Python CLI (`lightly-b2-select`) that streams an unlabeled image pool from Backblaze B2,
trains a small `lightly` SimCLR model on it from scratch, writes the embeddings to B2 as
Parquet shards, picks the most diverse subset with farthest-point sampling, and writes a
subset table, a manifest of presigned links for labelers, and a class-coverage report to B2.

- Entrypoints: the console script runs `src/b2_active_learning/entry.py` (`main`: a "starting"
  line naming the current startup step at once, before any library loads, then every 2 seconds), which calls `src/b2_active_learning/cli.py` (`main`, subcommands `prepare-eurosat`, `upload`,
  `embed`, `select`, `report`, `verify`, `cleanup`, `demo`); the steps live in
  `src/b2_active_learning/pipeline.py`.
- Extension points: a new backbone goes in `model.py` (`MODEL_NAMES`, `build_model`); a new
  augmentation or embedding view goes in `model.py` (`ssl_transform`, `embed_images`); a new
  selection strategy in `selection.py` (called from `pipeline.select_round`); a new output
  next to the others in `pipeline.py` (layout in its module docstring); new image formats in
  `images.IMAGE_EXTENSIONS`.

## Commands

| Purpose | Command | Needs B2 credentials |
|---|---|---|
| Setup | `make setup` (`uv sync --frozen`) | No |
| Offline tests (what CI runs) | `make test-offline` | No |
| Tests | `make test` (offline + real-B2 integration, 200 images) | Yes |
| Demo against real B2 | `make demo` (3,000 images; `KEEP=1` keeps the objects) | Yes |
| Read back a kept demo | `make verify NONCE=<nonce>` (mismatches and a summary; `ALL=1` lists every object) | Yes |
| Cleanup | `make cleanup NONCE=<nonce>` | Yes |
| Walkthrough inputs | `examples/fetch.sh` (200 EuroSAT tiles, gitignored), then `docs/walkthrough.md` | No (the walkthrough's B2 steps: yes) |

## B2 integration

- boto3 over the S3-compatible API. The only S3 client is built in
  `src/b2_active_learning/storage.py` (`make_s3_client`), with
  `Config(user_agent_extra="b2ai-lightly-active-learning-selection",
  request_checksum_calculation="when_required", response_checksum_validation="when_required")`
  and the endpoint `https://s3.<B2_REGION>.backblazeb2.com`. No framework builds its own client.
  `tests/test_config_and_client.py` fails if any boto3 client in `src/` lacks the user agent.
- S3 calls: `list_objects_v2`, `get_object`, `put_object`, `generate_presigned_url`; for
  test/demo cleanup and its verification also `delete_objects` on exact (key, VersionId) pairs
  and `list_object_versions`. All go through `storage.B2Store`.
- Configuration comes only from the environment or `.env`, under `B2_APPLICATION_KEY_ID`,
  `B2_APPLICATION_KEY`, `B2_BUCKET_NAME`, `B2_REGION` and `B2_PUBLIC_URL_BASE` (optional,
  unused by this CLI), with no aliases (`config.load_config`).
- The demo and tests against real B2 write and list only under
  `lightly-b2-active-learning-selection/<nonce>/`, with a new nonce per run
  (`demo` refuses a used one; the step commands with `--nonce` continue that run), and clean up
  only the exact object versions recorded in that run's ledger
  (`.local/runs/<nonce>/ledger.jsonl`, `storage.Ledger`, `pipeline.cleanup`), confirmed by a
  versions listing of the run prefix. Existing runs use their legacy prefix when all keys
  in the nonce's ledger belong to it. Normal use writes under `--prefix` (default: none).
  No bucket, lifecycle, CORS or key changes.

## Conventions

- Credentials, bucket names, account and bucket ids, tokens and signed URLs never reach output,
  logs or commits. `.env` and `.local/` stay gitignored. Presigned URLs live only in
  `manifest.json` in B2. Run ledgers under `.local/runs/` contain bucket-identifying version
  ids: never share or commit them.
- Parallel B2 work goes through `parallel.run_parallel`: on Ctrl-C or an error it cancels
  queued work and waits for requests in flight, so cleanup never races a worker.
- Keep the user informed: output starts at once; announce each step that may take over 10
  seconds (what it does, size or duration if known); show n of N, bytes or percent when the
  total is known (the percent is floored, so 100% only appears when the count reaches the
  total); progress goes to stderr and animates only on a terminal (this CLI never redraws in
  place: it prints plain lines). `progress.Progress(..., about=...)` and
  `progress.staged(label, about)` announce a step on its first line; `select` and `report`
  also announce their farthest-point sampling and random-baseline phases with their sizes.
  Tests: `tests/test_progress.py`.
- Operations that take noticeable time (download, upload, training, embedding, read-back)
  print progress to stderr at least every 2 seconds: `progress.Progress` has a heartbeat
  thread for slow single steps, is used as a context manager so the heartbeat stops on errors,
  and objects of 512 KiB or more (the checkpoint, embedding shards) show byte progress (`storage._CountingBody`,
  `storage._read_body`). Inside one slow step the text still changes: training reports the
  forward and backward pass per ResNet stage (`model.attach_stage_notes`), and embedding counts
  image views after each view (8 per image in `free`, 2 in `upright`, 64-image batches on CPU).
- Expected failures raise an `errors.SampleError` subclass; the CLI prints one line and exits
  with its code: 2 usage, 3 configuration, 4 B2 access, 5 missing or empty pool or embeddings,
  6 dataset download or checksum, 7 device, 8 nonce already used, 9 unsafe checkpoint,
  10 verification mismatch, 130 interrupted. `embed` writes `index.json` last, so an
  interrupted run never leaves a half-written embedding set that `select` would use.
- Library safety defaults stay on: checkpoints load with `torch.load(weights_only=True)`
  (`model.load_checkpoint`), Pillow's decompression-bomb limit stays at its default
  (`images.decode_image`), and nothing is written to local paths derived from object keys.
  Negative tests: `tests/test_safety.py`. Local folders: `prepare-eurosat --out` only replaces a
  pool whose `pool.json` carries `dataset.POOL_TOOL`, refuses any symbolic link in it (never
  follows one), deletes it file by file, and builds in a
  fresh `tempfile.mkdtemp` folder (`dataset.build_balanced_pool`); tests in
  `tests/test_selection_and_data.py`.
- The selection algorithm is this sample's own code (`selection.py`), not lightly's.
- No pretrained weights are downloaded: never add zoo or torchvision pretrained weights.
- Linux installs CPU-only PyTorch wheels through `[tool.uv.sources]` in `pyproject.toml`;
  commit `uv.lock` after any dependency change.
