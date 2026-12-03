"""Cache helpers shared by the data fetchers: request keys, file hashes and ``manifest.json``."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MANIFEST = "manifest.json"


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request_key(payload: Mapping[str, Any], prefix: str = "") -> str:
    """``prefix`` + the first 16 hex digits of the SHA-256 of ``payload`` as sorted JSON."""
    return prefix + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def utc_now() -> str:
    """The current UTC time, ISO 8601 to the second (the manifests' ``accessed_utc``)."""
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any] | None:
    """The JSON object in ``path``, or None if the file does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Write ``data`` as indented JSON with a final newline."""
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def verified_manifest(directory: Path, filename: str) -> dict[str, Any] | None:
    """The manifest of a cache directory holding one data file, or None if either is missing.

    Raises:
        ValueError: The file's SHA-256 differs from the one the manifest records.
    """
    path = directory / filename
    manifest = read_json(directory / MANIFEST) if path.exists() else None
    if manifest is not None and sha256_file(path) != manifest["sha256"][filename]:
        raise ValueError(f"{directory}: {filename} does not match its manifest hash; delete the directory")
    return manifest
