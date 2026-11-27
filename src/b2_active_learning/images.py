"""Safe decoding of untrusted image bytes read from B2.

Pillow's decompression-bomb limit (Image.MAX_IMAGE_PIXELS) stays at its
default. An image above the limit is rejected before its pixels are decoded,
and the caller skips it with a message.
"""

import io
import warnings

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
# Objects larger than this are skipped without decoding.
MAX_IMAGE_BYTES = 32 * 1024 * 1024


class ImageRejected(Exception):
    """This one image is skipped; the reason is safe to print."""


def is_image_key(key: str) -> bool:
    return key.lower().endswith(IMAGE_EXTENSIONS)


def decode_image(data: bytes, size: int) -> Image.Image:
    """Decode to RGB and resize to size x size. Raises ImageRejected."""
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageRejected(f"larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
    limit = Image.MAX_IMAGE_PIXELS
    with warnings.catch_warnings():
        # Pillow warns above the limit and raises above twice the limit; both reject here.
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            im = Image.open(io.BytesIO(data))
            w, h = im.size
            if limit is not None and w * h > limit:
                raise ImageRejected(f"{w}x{h} exceeds Pillow's decompression-bomb pixel limit")
            im = im.convert("RGB")
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise ImageRejected("exceeds Pillow's decompression-bomb pixel limit") from None
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
            raise ImageRejected("not a decodable image") from None
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    return im
