"""Universal evidence sufficiency and preprocessing-failure output contract."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping


REASON_CODES = (
    "decode_failed",
    "no_face",
    "low_detection_confidence",
    "multiple_face_ambiguity",
    "identity_track_failed",
    "insufficient_valid_frames",
    "insufficient_valid_clips",
    "cache_integrity_failed",
    "metadata_error",
)

REASON_PRIORITY = (
    "metadata_error",
    "decode_failed",
    "cache_integrity_failed",
    "no_face",
    "low_detection_confidence",
    "multiple_face_ambiguity",
    "identity_track_failed",
    "insufficient_valid_frames",
    "insufficient_valid_clips",
)

PLAIN_LANGUAGE = {
    "decode_failed": "The video could not be decoded reliably.",
    "no_face": "No usable face was found in the required frames.",
    "low_detection_confidence": "Detected faces did not meet the frozen confidence rule.",
    "multiple_face_ambiguity": "The primary face could not be identified unambiguously.",
    "identity_track_failed": "A consistent face identity could not be followed through the video.",
    "insufficient_valid_frames": "Too few valid face frames were available for a complete clip.",
    "insufficient_valid_clips": "Too few complete clips were available for analysis.",
    "cache_integrity_failed": "A required preprocessing artifact failed its integrity check.",
    "metadata_error": "Required video metadata was missing or invalid.",
}

MODEL_OUTPUT_FIELDS = (
    "model_logit", "predicted_class", "model_score", "calibrated_probability", "threshold_decision"
)


@dataclass(frozen=True)
class AnalysisOutcome:
    video_id: str
    dataset: str
    partition: str
    class_label: str
    source_group: str
    status: str
    reason_code: str | None
    plain_language_reason: str | None
    retry_guidance: str | None
    model_logit: float | None = None
    predicted_class: str | None = None
    model_score: float | None = None
    calibrated_probability: float | None = None
    threshold_decision: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"analyzed", "preprocessing_failed"}:
            raise ValueError("invalid_analysis_status")
        if self.status == "preprocessing_failed":
            if self.reason_code not in REASON_CODES:
                raise ValueError("invalid_preprocessing_failure_reason")
            if any(getattr(self, field) is not None for field in MODEL_OUTPUT_FIELDS):
                raise ValueError("preprocessing_failure_cannot_contain_model_output")
        elif self.reason_code is not None:
            raise ValueError("analyzed_outcome_cannot_have_failure_reason")

    def to_dict(self) -> dict: return asdict(self)


def failed_outcome(*, video_id: str, dataset: str, partition: str, class_label: str,
                   source_group: str, reason_code: str) -> AnalysisOutcome:
    if reason_code not in REASON_CODES: raise ValueError("invalid_preprocessing_failure_reason")
    return AnalysisOutcome(video_id, dataset, partition, class_label, source_group,
                           "preprocessing_failed", reason_code, PLAIN_LANGUAGE[reason_code],
                           "Verify the file and try again; contact the study operator if the failure repeats.")


def analyzed_outcome(*, video_id: str, dataset: str, partition: str, class_label: str,
                     source_group: str, **model_outputs) -> AnalysisOutcome:
    unknown = set(model_outputs) - set(MODEL_OUTPUT_FIELDS)
    if unknown: raise ValueError(f"unknown_model_output_fields:{sorted(unknown)}")
    return AnalysisOutcome(video_id, dataset, partition, class_label, source_group,
                           "analyzed", None, None, None, **model_outputs)


def primary_reason(observed_reasons: Iterable[str]) -> str:
    observed = set(observed_reasons)
    unknown = observed - set(REASON_CODES)
    if unknown: raise ValueError(f"unknown_reason_codes:{sorted(unknown)}")
    for reason in REASON_PRIORITY:
        if reason in observed: return reason
    raise ValueError("no_failure_reason")


def evaluate_evidence(*, video_id: str, dataset: str, partition: str, class_label: str,
                      source_group: str, observed_reasons: Iterable[str], valid_frames_per_clip: Iterable[int],
                      minimum_valid_frames: int, minimum_valid_clips: int) -> AnalysisOutcome:
    reasons = list(observed_reasons)
    if reasons:
        return failed_outcome(video_id=video_id, dataset=dataset, partition=partition,
                              class_label=class_label, source_group=source_group,
                              reason_code=primary_reason(reasons))
    counts = tuple(int(value) for value in valid_frames_per_clip)
    valid_clips = sum(value >= minimum_valid_frames for value in counts)
    if counts and max(counts) < minimum_valid_frames:
        reason = "insufficient_valid_frames"
    elif valid_clips < minimum_valid_clips:
        reason = "insufficient_valid_clips"
    else:
        return analyzed_outcome(video_id=video_id, dataset=dataset, partition=partition,
                                class_label=class_label, source_group=source_group)
    return failed_outcome(video_id=video_id, dataset=dataset, partition=partition,
                          class_label=class_label, source_group=source_group, reason_code=reason)


def scan_failed_response(outcome: AnalysisOutcome) -> dict:
    if outcome.status != "preprocessing_failed": raise ValueError("scan_failed_requires_preprocessing_failure")
    response = {
        "status": "preprocessing_failed", "title": "Scan Failed",
        "message": "Analysis Could Not Be Completed", "reason_code": outcome.reason_code,
        "reason": outcome.plain_language_reason, "retry_guidance": outcome.retry_guidance,
        "classification": None,
    }
    response.update({field: None for field in MODEL_OUTPUT_FIELDS})
    return response


def validate_exactly_one_outcome(manifest_video_ids: Iterable[str], outcomes: Iterable[AnalysisOutcome]) -> None:
    manifest = tuple(manifest_video_ids); rows = tuple(outcomes)
    counts = Counter(row.video_id for row in rows)
    if len(manifest) != len(set(manifest)): raise ValueError("duplicate_manifest_video_id")
    if set(counts) != set(manifest): raise ValueError("outcome_manifest_set_mismatch")
    if any(value != 1 for value in counts.values()): raise ValueError("not_exactly_one_outcome_per_video")


def stratified_failure_report(outcomes: Iterable[AnalysisOutcome]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[AnalysisOutcome]] = {}
    for outcome in outcomes:
        groups.setdefault((outcome.dataset, outcome.class_label, outcome.source_group), []).append(outcome)
    rows = []
    for (dataset, class_label, source_group), values in sorted(groups.items()):
        failures = [row for row in values if row.status == "preprocessing_failed"]
        reasons = Counter(row.reason_code for row in failures)
        rows.append({"dataset": dataset, "class_label": class_label, "source_group": source_group,
                     "n_manifest_videos": len(values), "n_analyzed": len(values) - len(failures),
                     "n_preprocessing_failed": len(failures), "failure_rate": len(failures) / len(values),
                     "reason_counts": {reason: reasons.get(reason, 0) for reason in REASON_CODES}})
    return rows

