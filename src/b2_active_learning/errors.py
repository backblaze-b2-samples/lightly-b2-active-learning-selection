"""Expected failures, each with its own exit code so callers can tell them apart.

The CLI prints the message (never a stack trace) and exits with `exit_code`.
Messages never contain credentials, bucket names, ids or signed URLs.
"""


class SampleError(Exception):
    exit_code = 1


class UsageError(SampleError):
    """The requested command options cannot be used together."""

    exit_code = 2


class ConfigError(SampleError):
    """Missing or invalid configuration (env vars, flags)."""

    exit_code = 3


class B2AccessError(SampleError):
    """B2 rejected the request or was unreachable: credentials, permissions, bucket, endpoint."""

    exit_code = 4


class PoolError(SampleError):
    """The pool, embeddings or selection the command needs is missing or empty."""

    exit_code = 5


class DatasetError(SampleError):
    """The demo dataset could not be downloaded or failed its checksum."""

    exit_code = 6


class DeviceError(SampleError):
    """The requested compute device is not available."""

    exit_code = 7


class PrefixInUseError(SampleError):
    """A test or demo run prefix was already used (a nonce is never reused)."""

    exit_code = 8


class UnsafeInputError(SampleError):
    """Untrusted input was rejected (unsafe checkpoint)."""

    exit_code = 9


class VerificationError(SampleError):
    """Read-back or link verification found a mismatch."""

    exit_code = 10


INTERRUPTED_EXIT_CODE = 130
