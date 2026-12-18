#!/usr/bin/env python3
"""Shared, deterministic utilities for the corrective Phase 1--14 execution."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOTS = tuple(
    (ROOT / name).resolve()
    for name in ("FaceForensics++", "Celeb-DF-v2", "DeeperForensics-1.0")
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def path_is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve())
        return True
    except ValueError:
        return False


def assert_generated_path(path: Path) -> None:
    """Fail closed when generated output would land below a source dataset root."""
    resolved = path.resolve(strict=False)
    for dataset_root in DATASET_ROOTS:
        if path_is_within(resolved, dataset_root):
            raise ValueError(f"generated output is inside protected dataset root: {resolved}")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    assert_generated_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=False) + "\n")


def atomic_write_yaml(path: Path, value: Any) -> None:
    atomic_write_text(path, yaml.safe_dump(value, sort_keys=False, width=120))


def atomic_write_parquet(path: Path, table: Any, **kwargs: Any) -> None:
    import pyarrow.parquet as pq

    assert_generated_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.partial"
    try:
        pq.write_table(table, temporary, **kwargs)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def combined_digest(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    normalized = sorted({Path(path).resolve() for path in paths})
    for path in normalized:
        relative = path.relative_to(ROOT.resolve()).as_posix() if path_is_within(path, ROOT) else str(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def canonical_video_paths() -> list[Path]:
    """Return each physical source video once; never traverse legacy split links/placeholders."""
    paths: list[Path] = []
    ffpp = ROOT / "FaceForensics++"
    for compression in ("c23", "c40"):
        paths.extend(sorted((ffpp / "original_sequences/youtube" / compression / "videos").glob("*.mp4")))
        paths.extend(sorted((ffpp / "manipulated_sequences/Deepfakes" / compression / "videos").glob("*.mp4")))
    celeb = ROOT / "Celeb-DF-v2"
    for subset in ("Celeb-real", "Celeb-synthesis", "YouTube-real"):
        paths.extend(sorted((celeb / subset).glob("*.mp4")))
    deeper = ROOT / "DeeperForensics-1.0/manipulated_videos"
    for directory in sorted(path for path in deeper.iterdir() if path.is_dir()):
        paths.extend(sorted(directory.glob("*.mp4")))
    unique = {path.resolve(): path for path in paths}
    return sorted(unique.values(), key=lambda item: item.relative_to(ROOT).as_posix())


def source_stat_fingerprint(paths: Iterable[Path] | None = None) -> dict[str, Any]:
    selected = canonical_video_paths() if paths is None else sorted(paths)
    digest = hashlib.sha256()
    total_bytes = 0
    for path in selected:
        stat = path.stat()
        relative = path.relative_to(ROOT).as_posix()
        total_bytes += stat.st_size
        digest.update(f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return {
        "file_count": len(selected),
        "total_bytes": total_bytes,
        "sha256_of_relative_path_size_mtime_ns": digest.hexdigest(),
    }


def load_parquet(path: Path):
    import pyarrow.parquet as pq

    return pq.read_table(path)

