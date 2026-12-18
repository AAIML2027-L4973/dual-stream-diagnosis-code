"""Fail-closed partition access for model/preprocessing selection procedures."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


DEVELOPMENT_PARTITIONS = frozenset({"train", "val", "validation"})
TEST_PARTITIONS = frozenset({"test", "transfer", "target"})
SELECTION_PURPOSES = frozenset({"preprocessing_threshold", "hpo", "early_stopping", "calibration"})


def canonical_partition(value: str) -> str:
    partition = str(value).strip().lower()
    return "val" if partition == "validation" else partition


def assert_development_partition(partition: str, *, purpose: str) -> str:
    """Return a canonical development alias or reject the request before data access."""
    if purpose not in SELECTION_PURPOSES:
        raise ValueError(f"unknown_selection_purpose:{purpose}")
    normalized = canonical_partition(partition)
    if normalized not in {"train", "val"}:
        raise PermissionError(f"test_or_target_partition_unreachable_for_{purpose}:{normalized}")
    return normalized


def development_rows(
    rows: Iterable[Mapping[str, object]], *, purpose: str, allowed: tuple[str, ...] = ("train", "val")
) -> list[Mapping[str, object]]:
    """Select only explicitly allowed development rows and fail if an alias is unsafe."""
    normalized_allowed = {assert_development_partition(item, purpose=purpose) for item in allowed}
    output: list[Mapping[str, object]] = []
    for row in rows:
        normalized = canonical_partition(str(row["partition"]))
        if normalized in normalized_allowed:
            assert_development_partition(normalized, purpose=purpose)
            output.append(row)
    return output
