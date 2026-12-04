"""Strict configuration encoding and decoding, with no file I/O."""

from .v1 import (
    decode_config,
    encode_config,
    fill_absent_mtp,
    fill_absent_spec_defaults,
    parse_draft,
)

__all__ = [
    "decode_config",
    "encode_config",
    "fill_absent_mtp",
    "fill_absent_spec_defaults",
    "parse_draft",
]
