"""B2 configuration from the environment, or from a dotenv file in the working directory."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .errors import ConfigError

REQUIRED = ("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY", "B2_BUCKET_NAME", "B2_REGION")
# B2 regions look like <area>-<direction>-<3 digits>; see the example in .env.example.
REGION_RE = re.compile(r"^[a-z]{2}-[a-z]+-[0-9]{3}$")


@dataclass(frozen=True)
class B2Config:
    key_id: str = field(repr=False)
    key: str = field(repr=False)
    bucket: str = field(repr=False)
    region: str
    public_url_base: str | None = field(default=None, repr=False)

    @property
    def endpoint(self) -> str:
        return f"https://s3.{self.region}.backblazeb2.com"


def load_config(env=None) -> B2Config:
    """Read the B2 settings.

    `env` defaults to os.environ after loading the dotenv file in the working
    directory, if any (values already exported win).
    """
    if env is None:
        dotenv = Path.cwd() / ".env"
        if dotenv.is_file():
            load_dotenv(dotenv, override=False)
        env = os.environ
    values = {k: (env.get(k) or "").strip() for k in REQUIRED}
    missing = [k for k, v in values.items() if not v]
    if missing:
        raise ConfigError(
            "missing " + ", ".join(missing)
            + ": copy .env.example to .env and fill in your B2 values (or export them)"
        )
    region = values["B2_REGION"]
    if not REGION_RE.match(region):
        raise ConfigError(
            "B2_REGION is not a valid B2 region name: use the region from your bucket's "
            "S3 endpoint (the part between 's3.' and '.backblazeb2.com')"
        )
    public = (env.get("B2_PUBLIC_URL_BASE") or "").strip() or None
    return B2Config(
        key_id=values["B2_APPLICATION_KEY_ID"],
        key=values["B2_APPLICATION_KEY"],
        bucket=values["B2_BUCKET_NAME"],
        region=region,
        public_url_base=public,
    )
