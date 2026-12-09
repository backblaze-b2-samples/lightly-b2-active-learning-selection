"""Progress keeps printing during long single steps: a slow batch, a large object transfer (offline)."""

import re
import time

import numpy as np
import pytest
import torch
from fakes import FakeS3
from PIL import Image

from b2_active_learning import model, pipeline, progress
from b2_active_learning.storage import B2Store, Ledger


def lines(err: str, label: str) -> list[str]:
    return [l for l in err.splitlines() if l.startswith(label + ":") and "starting" not in l]


def test_heartbeat_repeats_the_line_while_nothing_advances_and_stops_after(capsys):
    with progress.Progress("slow stage", 3, "steps", interval=0.1) as p:
        p.note("step 1 of 3 running")
        time.sleep(0.65)
        p.done()
    during = lines(capsys.readouterr().err, "slow stage")
    assert len(during) >= 4 and all("step 1 of 3 running" in l for l in during[:-1])
    time.sleep(0.3)
    assert lines(capsys.readouterr().err, "slow stage") == []  # heartbeat stopped


def test_heartbeat_stops_when_the_stage_fails(capsys):
    try:
        with progress.Progress("failing stage", 1, "", interval=0.05):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    capsys.readouterr()
    time.sleep(0.3)
    assert capsys.readouterr().err == ""


class _SlowModel(torch.nn.Module):
    """Stands in for one slow forward pass (a big batch on CPU)."""

    def forward(self, x):
        time.sleep(0.1)
        return torch.zeros(len(x), model.EMBEDDING_DIM)


def test_slow_embedding_batch_still_prints_every_interval(monkeypatch, capsys):
    monkeypatch.setattr(progress, "DEFAULT_INTERVAL", 0.15)
    ims = [Image.new("RGB", (16, 16)) for _ in range(4)]
    out = model.embed_images(_SlowModel(), ims, torch.device("cpu"), 16)  # 8 views x 0.1 s, one chunk
    assert out.shape == (4, model.EMBEDDING_DIM)
    embed_lines = lines(capsys.readouterr().err, "embed")
    assert len(embed_lines) >= 4  # heartbeats inside the single 0.8 s chunk, then done


def test_large_checkpoint_upload_and_download_show_byte_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(progress, "DEFAULT_INTERVAL", 0.1)
    s3 = FakeS3()
    s3.chunk_delay = 0.03  # per MiB, so 20 MiB takes about 0.6 s each way
    store = B2Store(s3, "bucket", pipeline.run_prefix("progress-test"), Ledger(tmp_path / "l.jsonl"))
    data = np.random.default_rng(0).bytes(20 * 1024 * 1024)
    key = "embeddings/demo/simclr-resnet18/checkpoint.pt"
    store.put(key, data)
    assert store.get(key) == data
    err = capsys.readouterr().err
    for label in (f"upload {key}", f"download {key}"):
        got = lines(err, label)
        assert len(got) >= 3, err
        amounts = [float(re.search(r": ([0-9.]+)/", l).group(1)) for l in got]
        assert amounts == sorted(amounts) and amounts[-1] == 21.0 and "done" in got[-1]


def test_entry_point_prints_starting_lines_until_the_first_output(monkeypatch, capsys):
    from b2_active_learning import cli, entry

    def slow_cli():
        time.sleep(4.5)  # stands in for library loading and connecting
        progress.log("first line")
        time.sleep(2.5)
        return 0

    monkeypatch.setattr(cli, "main", slow_cli)
    monkeypatch.setattr(progress, "FIRST_LINE", __import__("threading").Event())
    monkeypatch.setattr(entry, "FIRST_LINE", progress.FIRST_LINE)
    assert entry.main() == 0
    err = capsys.readouterr().err.splitlines()
    assert [l for l in err if l.startswith("starting:")][:2] and err.index("first line") >= 2
    assert all(l.startswith("starting:") for l in err[:err.index("first line")])
    assert not any(l.startswith("starting:") for l in err[err.index("first line") + 1:])


def test_embedding_counter_advances_after_every_view_inside_a_batch(monkeypatch, capsys):
    monkeypatch.setattr(progress, "DEFAULT_INTERVAL", 0.15)
    ims = [Image.new("RGB", (16, 16)) for _ in range(4)]
    model.embed_images(_SlowModel(), ims, torch.device("cpu"), 16)  # one batch, 8 views of 0.1 s
    counts = [int(re.search(r": (\d+)/32 image views", l).group(1))
              for l in lines(capsys.readouterr().err, "embed")]
    assert counts == sorted(counts) and len(set(counts)) >= 4 and counts[-1] == 32


@pytest.mark.parametrize("orientation, view_count", [("free", 8), ("upright", 2)])
def test_embedding_orientation_views_and_progress(orientation, view_count, capsys):
    class CornerProbe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.views = 0

        def forward(self, x):
            self.views += 1
            return x[:, :1, 0, 0]

    image = Image.new("RGB", (16, 16))
    image.putpixel((0, 0), (255, 0, 0))
    probe = CornerProbe()
    embeddings = model.embed_images(
        probe, [image, image.transpose(Image.Transpose.ROTATE_90)], torch.device("cpu"),
        16, orientation=orientation,
    )
    assert probe.views == view_count
    err = capsys.readouterr().err
    assert f"embed: starting ({2 * view_count} image views)" in err
    assert f"embed: {2 * view_count}/{2 * view_count} image views (100%) done" in err
    if orientation == "free":
        np.testing.assert_allclose(embeddings[0], embeddings[1], atol=1e-6)
    else:
        assert embeddings[0, 0] > embeddings[1, 0]


def test_training_progress_text_changes_inside_one_step(monkeypatch):
    notes = []
    real_note = progress.Progress.note
    monkeypatch.setattr(progress.Progress, "note", lambda self, extra: (notes.append(extra), real_note(self, extra)))
    ims = [Image.new("RGB", (32, 32), (i * 40, 0, 0)) for _ in range(2) for i in range(4)]
    net = model.train_simclr(ims, model.TrainConfig(epochs=1, batch_size=8, image_size=32), torch.device("cpu"))
    for part in ("stem", "layer1.0", "layer1.1", "layer4.1", "projection_head"):
        assert any(f"view 1 forward {part}" in n for n in notes), notes
        assert any(f"view 2 forward {part}" in n for n in notes), notes
        assert any(f"batch 1/1 backward {part}" in n for n in notes), notes
    assert any("optimizer step" in n for n in notes)
    assert len(notes) >= 15  # many text changes within the single training step
    # the hooks are removed after training, so embedding does not report training stages
    for name in model.STAGE_MODULES:
        assert not net.get_submodule(name)._forward_hooks


def test_listing_reports_each_page(tmp_path):
    s3 = FakeS3()
    for i in range(7):
        s3.seed(f"pool/c/img-{i}.png", b"x")
    store = B2Store(s3, "bucket", "")
    pages = []
    listed = store.list("pool/c/", on_page=pages.append)
    assert len(listed) == 7 and sum(pages) == 7 and len(pages) >= 3  # the fake pages by 2


def test_staged_steps_name_their_parts(monkeypatch, capsys):
    monkeypatch.setattr(progress, "DEFAULT_INTERVAL", 0.1)

    @progress.staged("demo step")
    def step():
        progress.stage_note("part one")
        time.sleep(0.25)
        progress.stage_note("part two")
        time.sleep(0.25)
        return 7

    assert step() == 7
    got = lines(capsys.readouterr().err, "demo step")
    assert any("part one" in l for l in got) and any("part two" in l for l in got)
    progress.stage_note("outside any step")  # no staged step: does nothing


def test_cleanup_reports_each_listing_page(tmp_path, monkeypatch):
    notes = []
    real_note = progress.Progress.note
    monkeypatch.setattr(progress.Progress, "note", lambda self, extra: (notes.append(extra), real_note(self, extra)))
    store = B2Store(FakeS3(), "bucket", pipeline.run_prefix("cleanup-progress"), Ledger(tmp_path / "l.jsonl"))
    for i in range(5):
        store.put(f"pool/c/img-{i}.png", b"x")
    res = pipeline.cleanup(store, store.ledger)
    assert res["versions_left"] == res["markers_left"] == res["objects_left"] == 0
    assert any("versions listed" in n for n in notes) and any("current objects listed" in n for n in notes)
    assert any("5/5 object versions deleted" in n for n in notes)


def test_verify_listings_report_progress(tmp_path, monkeypatch, capsys):
    import argparse

    from b2_active_learning import cli

    store = B2Store(FakeS3(), "bucket", pipeline.run_prefix("verify-progress"), Ledger(tmp_path / "l.jsonl"))
    for i in range(5):
        store.put(f"pool/c/img-{i}.png", b"x")
    pages, totals = [], []
    real_update, real_set = progress.Progress.update, progress.Progress.set
    monkeypatch.setattr(progress.Progress, "update",
                        lambda self, n=1, extra="": (pages.append((self.label, n)), real_update(self, n, extra)))
    monkeypatch.setattr(progress.Progress, "set",
                        lambda self, n, extra="": (totals.append((self.label, n)), real_set(self, n, extra)))
    monkeypatch.setattr(cli, "_store", lambda args, ledger_required=False: store)
    cli.cmd_verify(argparse.Namespace(all=False, json=False))
    err = capsys.readouterr().err
    assert "verify: list run prefix: 5 objects listed done" in err
    assert "verify: list versions: 5 versions and delete markers listed done" in err
    # both listings advance after every page (the fake pages by 2); the versions count is a
    # running total, so the done line shows 5, not the sum of the totals
    assert [n for label, n in pages if label == "verify: list run prefix"] == [2, 2, 1]
    assert [n for label, n in totals if label == "verify: list versions"] == [2, 4, 5]


def test_ctrl_c_while_loading_libraries_prints_one_interrupt_line(monkeypatch, capsys):
    import types

    from b2_active_learning import entry

    def interrupted(name):
        raise KeyboardInterrupt

    monkeypatch.setattr(entry, "importlib", types.SimpleNamespace(import_module=interrupted))
    monkeypatch.setattr(progress, "FIRST_LINE", __import__("threading").Event())
    monkeypatch.setattr(entry, "FIRST_LINE", progress.FIRST_LINE)
    assert entry.main() == 130
    err = capsys.readouterr().err
    assert err.splitlines() == ["starting: loading PyTorch",
                                "interrupted while loading PyTorch: nothing was read or written"]


def test_ctrl_c_during_parallel_requests_names_the_requests_in_flight(monkeypatch, capsys):
    import _thread
    import threading

    import pytest

    from b2_active_learning import parallel

    monkeypatch.setattr(parallel, "NOTE_INTERVAL", 0.2)
    started, finished = [], []
    lock = threading.Lock()

    def request(i):
        with lock:
            started.append(i)
        if i == 0:
            time.sleep(0.1)
            _thread.interrupt_main()
        time.sleep(0.3 + 0.2 * (i % 4))  # in-flight requests finish at different times
        with lock:
            finished.append(i)

    with pytest.raises(KeyboardInterrupt):
        parallel.run_parallel(request, range(40), 4)
    notes = [l for l in capsys.readouterr().err.splitlines() if l.startswith("interrupted:")]
    counts = [int(re.search(r"waiting for (\d+) request", l).group(1)) for l in notes if "waiting" in l]
    assert counts and counts[0] >= 1 and counts == sorted(counts, reverse=True) and len(set(counts)) >= 2
    assert notes[-1].startswith("interrupted: all requests in flight finished")
    assert sorted(started) == sorted(finished) and len(started) < 40  # nothing left running, rest skipped


def test_entry_point_prints_its_first_line_before_loading_any_library(monkeypatch, capsys):
    import types

    from b2_active_learning import entry

    seen = []

    def import_module(name):  # the first heavy import: what has the user seen by now?
        seen.append(capsys.readouterr().err)
        raise KeyboardInterrupt

    monkeypatch.setattr(entry, "importlib", types.SimpleNamespace(import_module=import_module))
    monkeypatch.setattr(progress, "FIRST_LINE", __import__("threading").Event())
    monkeypatch.setattr(entry, "FIRST_LINE", progress.FIRST_LINE)
    entry.main()
    assert seen and seen[0].splitlines()[:1] == ["starting: loading PyTorch"]


def test_percent_never_rounds_up_to_100_before_the_count_reaches_the_total(capsys):
    with progress.Progress("upload pool", 1000, "images", interval=60) as p:
        p.set(999)
        p.done()
    p = progress.Progress("upload pool", 1000, "images", interval=60)
    p.set(1000)
    p.done()
    done = [l for l in capsys.readouterr().err.splitlines() if "done" in l]
    assert "999/1000 images (99%) done" in done[0], done
    assert "1000/1000 images (100%) done" in done[1], done


def test_select_and_report_announce_each_phase_with_its_size_before_running_it(tmp_path, capsys):
    from test_pipeline_offline import COLL, CPU, MODEL, TINY, make_pool

    store = B2Store(FakeS3(), "bucket", pipeline.run_prefix("announce"), Ledger(tmp_path / "l.jsonl"))
    pipeline.upload_pool(store, make_pool(tmp_path / "pool"), COLL)
    pipeline.embed_collection(store, COLL, MODEL, TINY, CPU)
    capsys.readouterr()
    pipeline.select_round(store, COLL, MODEL, "round-001", 4)
    labels = {f"img-{i:02d}.png": str(i % 3) for i in range(12)}
    pipeline.report_round(store, COLL, MODEL, "round-001", labels, trials=20)
    err = capsys.readouterr().err.splitlines()

    def first(prefix):
        return next(i for i, l in enumerate(err) if l.startswith(prefix))

    # each staged step says what it will do before doing it
    assert "farthest-point sampling" in err[first("select: starting")]
    assert "random baseline" in err[first("report: starting")]
    # the inner phases name their known size before they run
    fps = first("select: farthest-point sampling: 4 picks from 12 candidates")
    assert fps < first("select: done")
    rnd = first("report: random baseline: 20 trials of 4 images from 12 labeled candidates")
    assert rnd < first("report: done")
