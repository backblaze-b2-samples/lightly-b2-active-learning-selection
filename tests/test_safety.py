"""Negative tests for untrusted input: checkpoints, oversized images, devices (offline)."""

import io
import pickle

import pytest
import torch
from PIL import Image

from b2_active_learning import images, model
from b2_active_learning.errors import DeviceError, UnsafeInputError

EXECUTED = []


class Payload:
    """A pickle that would run code on load (here: append to EXECUTED)."""

    def __reduce__(self):
        return (EXECUTED.append, ("payload ran",))


def test_pickle_payload_checkpoint_is_rejected_and_never_executed():
    buf = io.BytesIO()
    torch.save({"model_name": "simclr-resnet18", "state_dict": {}, "x": Payload()}, buf)
    with pytest.raises(UnsafeInputError):
        model.load_checkpoint(buf.getvalue(), "simclr-resnet18")
    assert EXECUTED == []


@pytest.mark.filterwarnings("ignore:Detected pickle protocol")
def test_raw_pickle_bytes_are_rejected():
    with pytest.raises(UnsafeInputError):
        model.load_checkpoint(pickle.dumps(Payload()), "simclr-resnet18")
    assert EXECUTED == []


def test_checkpoint_round_trip():
    net = model.build_model("simclr-resnet18")
    data = model.checkpoint_bytes(net, model.TrainConfig(epochs=1), "simclr-resnet18")
    loaded, cfg = model.load_checkpoint(data, "simclr-resnet18")
    assert cfg.epochs == 1
    a, b = net.state_dict(), loaded.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_checkpoint_with_no_orientation_defaults_to_free():
    name = "simclr-resnet18"
    net = model.build_model(name)
    buf = io.BytesIO()
    torch.save({"model_name": name, "train_config": {"epochs": 1}, "state_dict": net.state_dict()}, buf)
    _, cfg = model.load_checkpoint(buf.getvalue(), name)
    assert cfg.orientation == "free"


def test_checkpoint_for_another_model_is_rejected():
    buf = io.BytesIO()
    torch.save({"model_name": "other", "state_dict": {}}, buf)
    with pytest.raises(UnsafeInputError):
        model.load_checkpoint(buf.getvalue(), "simclr-resnet18")


def test_decompression_bomb_limit_stays_on_and_rejects_before_decoding():
    assert Image.MAX_IMAGE_PIXELS is not None
    # 1-bit image just above Pillow's default limit: tiny as PNG, huge once decoded to RGB.
    side_w, side_h = 10_000, Image.MAX_IMAGE_PIXELS // 10_000 + 1
    buf = io.BytesIO()
    Image.new("1", (side_w, side_h)).save(buf, "PNG")
    with pytest.raises(images.ImageRejected) as e:
        images.decode_image(buf.getvalue(), 64)
    assert "decompression-bomb" in str(e.value)


def test_non_image_bytes_are_rejected():
    with pytest.raises(images.ImageRejected):
        images.decode_image(b"not an image", 64)


def test_normal_image_decodes_and_resizes():
    buf = io.BytesIO()
    Image.new("RGB", (80, 40), (10, 20, 30)).save(buf, "JPEG")
    assert images.decode_image(buf.getvalue(), 64).size == (64, 64)


def test_unavailable_devices_give_device_errors(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(DeviceError):
        model.pick_device("cuda")
    with pytest.raises(DeviceError):
        model.pick_device("mps")
    assert model.pick_device("auto").type == "cpu"
