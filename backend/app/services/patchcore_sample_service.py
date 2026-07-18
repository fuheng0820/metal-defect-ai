"""Independent whole-image sample intake and review for PatchCore datasets."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import uuid
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from backend.app.database.sqlite import get_connection
from backend.app.services import image_quality_runtime, image_quality_service
from backend.app.utils.image_upload import MAX_IMAGE_BYTES, validate_image_upload
from backend.app.utils.paths import PROJECT_ROOT, UPLOADS_DIR, ensure_storage_dirs, path_to_url


CONFIG_PATH = PROJECT_ROOT / "configs" / "patchcore_dataset.yaml"
SAMPLE_ROOT = UPLOADS_DIR / "patchcore_samples"
VALID_STATUSES = {"uploaded", "quality_checked", "pending_review", "reviewed", "excluded", "archived"}
VALID_LABELS = {"good", "anomaly", "uncertain", "unreviewed"}
VALID_SOURCE_TYPES = {"production_capture", "laboratory_capture", "formal_case", "public_dataset", "legacy_upload", "synthetic_test"}
VALID_USAGES = {"training_good", "validation_good", "validation_anomaly", "test_good", "test_anomaly", "holdout", "excluded", "unassigned"}
GOOD_USAGES = {"training_good", "validation_good", "test_good", "holdout", "unassigned", "excluded"}
ANOMALY_USAGES = {"validation_anomaly", "test_anomaly", "holdout", "unassigned", "excluded"}
UNCERTAIN_USAGES = {"holdout", "unassigned", "excluded"}
RESULT_ASSET_ROLES = {"result_overlay", "segmentation_mask", "visualization_heatmap", "anomaly_heatmap"}
SUSPICIOUS_TOKENS = ("overlay", "annotated", "prediction", "segmentation_mask", "visualization_heatmap", "anomaly_heatmap")
PUBLIC_LICENSE_BLOCKER = "PUBLIC_DATASET_LICENSE_UNKNOWN"


class PatchCoreSampleError(ValueError):
    pass


class PatchCoreSampleNotFoundError(PatchCoreSampleError):
    pass


class PatchCoreSampleConflictError(PatchCoreSampleError):
    pass


class PatchCoreSampleQualityBlocked(PatchCoreSampleError):
    def __init__(self, outcome: image_quality_runtime.QualityRuntimeOutcome):
        super().__init__("图片因技术性输入问题无法进入 PatchCore 样本审核。")
        self.outcome = outcome
        self.request_id = f"QREQ_{uuid.uuid4().hex[:16].upper()}"
        self.status_code = outcome.http_status or 422


@lru_cache(maxsize=1)
def load_sample_config() -> dict[str, Any]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    readiness = config.get("readiness") or {}
    required = {
        "minimum_train_good", "minimum_validation_good", "minimum_validation_anomaly",
        "minimum_test_good", "minimum_test_anomaly", "minimum_source_groups", "maximum_missing_metadata_ratio",
    }
    missing = sorted(required - set(readiness))
    if missing:
        raise RuntimeError(f"PatchCore sample readiness config missing: {', '.join(missing)}")
    return config


def upload_sample(
    *, file_bytes: bytes, filename: str, content_type: str | None,
    source_type: str, material_type: str, process_type: str,
    material_grade: str | None = None, batch_id: str | None = None,
    production_line: str | None = None, acquisition_device: str | None = None,
    camera_position: str | None = None, illumination: str | None = None,
    magnification: str | None = None, acquisition_time: str | None = None,
    source_dataset: str | None = None, source_group: str | None = None,
    source_record_id: str | None = None, source_case_id: str | None = None,
    asset_role: str = "original_image", license_data: dict[str, Any] | None = None,
    actor_id: str | None = None,
    _quality_preflight: tuple[Image.Image | None, dict[str, Any], image_quality_runtime.QualityRuntimeOutcome] | None = None,
) -> dict[str, Any]:
    source_type = _required(source_type, "source_type")
    material_type = _required(material_type, "material_type")
    process_type = _required(process_type, "process_type")
    if source_type not in VALID_SOURCE_TYPES:
        raise PatchCoreSampleError("source_type不合法。")
    decoded, quality, quality_v1 = _quality_preflight or preflight_sample_upload(
        file_bytes=file_bytes,
        filename=filename,
        content_type=content_type,
    )
    if decoded is not None:
        perceptual_hash = _average_hash(decoded)
        decoded.close()
    else:
        perceptual_hash = None
    stored_quality = dict(quality)
    if quality_v1.payload is not None:
        stored_quality["quality_v1"] = quality_v1.payload
    stored_quality["quality_shadow"] = {
        "configured_mode": quality_v1.configured_mode,
        "enforcement_mode": quality_v1.enforcement_mode,
        "enforcement_scope": quality_v1.enforcement_scope,
        "enforcement_applied": quality_v1.enforcement_applied,
        "inference_blocked": quality_v1.inference_blocked,
        "block_recommended": quality_v1.block_recommended,
        "reason": quality_v1.reason,
        "warning_codes": quality_v1.warning_codes,
        "profile": "patchcore_samples",
    }
    digest = hashlib.sha256(file_bytes).hexdigest()
    sample_id = f"PCS_{uuid.uuid4().hex[:14].upper()}"
    safe_suffix = _safe_suffix(filename)
    original_filename = Path(filename or "image").name[:255] or f"image{safe_suffix}"
    now = _now()
    exclusion_reasons: list[str] = []
    warnings: list[str] = []
    if quality.get("status") == "reject":
        exclusion_reasons.append("QUALITY_REJECT")
    elif quality.get("status") == "warning":
        warnings.append("QUALITY_WARNING")
    if source_type == "synthetic_test":
        exclusion_reasons.append("SYNTHETIC_TEST_NOT_FORMAL_CANDIDATE")
    if asset_role != "original_image" or asset_role in RESULT_ASSET_ROLES:
        exclusion_reasons.append("NOT_ORIGINAL_IMAGE")
    if any(token in original_filename.lower() for token in SUSPICIOUS_TOKENS):
        warnings.append("SUSPECTED_RESULT_ARTIFACT_FILENAME")
        exclusion_reasons.append("SUSPECTED_RESULT_ARTIFACT")
    license_value = _normalize_license(license_data)
    if source_type == "public_dataset" and license_value.get("status") in {None, "", "license_unknown"}:
        exclusion_reasons.append(PUBLIC_LICENSE_BLOCKER)
    ensure_storage_dirs()
    SAMPLE_ROOT.mkdir(parents=True, exist_ok=True)
    sample_dir = SAMPLE_ROOT / sample_id
    sample_dir.mkdir()
    image_path = sample_dir / f"original{safe_suffix}"
    image_path.write_bytes(file_bytes)
    try:
        with get_connection() as connection:
            source_context = _validate_source_context(
                connection, source_type=source_type, source_case_id=source_case_id,
                uploaded_sha256=digest, license_value=license_value,
            )
            duplicate = _duplicate_context(connection, digest, perceptual_hash)
            duplicate_group = duplicate["duplicate_group"]
            conflict_status = "potential" if duplicate["reviewed_labels"] else "none"
            conflict_reasons = ["DUPLICATE_REVIEW_REQUIRED"] if duplicate["reviewed_labels"] else []
            review_blockers = _review_blocking_reasons(exclusion_reasons)
            initial_inclusion = "excluded" if exclusion_reasons else "pending_review"
            values = (
                sample_id, None, _nullable(source_record_id) or source_context.get("record_id"), _nullable(source_case_id), source_type,
                _nullable(source_dataset), _nullable(source_group), _dump(license_value), "uploaded", "unreviewed",
                "whole_image", material_type, _nullable(material_grade), process_type, _nullable(batch_id),
                _nullable(production_line), _nullable(acquisition_device), _nullable(camera_position),
                _nullable(illumination), _nullable(magnification), _nullable(acquisition_time), str(image_path),
                path_to_url(image_path), original_filename, asset_role, digest, perceptual_hash, duplicate_group,
                str(quality.get("status") or "reject"), _dump(stored_quality), initial_inclusion,
                _dump(exclusion_reasons), conflict_status, _dump(conflict_reasons),
                "excluded" if review_blockers else "unassigned", now, now,
            )
            connection.execute(
                """INSERT INTO patchcore_samples (
                    sample_id, image_id, source_record_id, source_case_id, source_type, source_dataset,
                    source_group, license_json, status, whole_image_label, label_scope, material_type,
                    material_grade, process_type, batch_id, production_line, acquisition_device,
                    camera_position, illumination, magnification, acquisition_time, image_path, image_url,
                    original_filename, asset_role, image_sha256, perceptual_hash, duplicate_group,
                    quality_status, quality_json, inclusion_status, exclusion_reasons_json,
                    conflict_status, conflict_reasons_json, intended_usage, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                values,
            )
            _event(connection, sample_id, "SAMPLE_UPLOADED", None, "uploaded", actor_id, {
                "source_type": source_type, "asset_role": asset_role, "sha256_prefix": digest[:12],
                "duplicate_sample_ids": duplicate["sample_ids"], "warnings": warnings,
            }, now)
            connection.execute("UPDATE patchcore_samples SET status = 'quality_checked', row_version = row_version + 1 WHERE sample_id = ?", (sample_id,))
            _event(connection, sample_id, "QUALITY_CHECKED", "uploaded", "quality_checked", actor_id, {
                "quality_status": quality.get("status"), "issues": list(quality.get("issues") or []),
                "quality_v1_status": quality_v1.assessment.status if quality_v1.assessment else None,
                "quality_v1_profile": "patchcore_samples" if quality_v1.assessment else None,
                "quality_v1_warning_codes": quality_v1.warning_codes,
            }, now)
            if review_blockers:
                connection.execute("UPDATE patchcore_samples SET status = 'excluded', row_version = row_version + 1 WHERE sample_id = ?", (sample_id,))
                _event(connection, sample_id, "SAMPLE_EXCLUDED", "quality_checked", "excluded", actor_id, {
                    "reason_codes": review_blockers,
                }, now)
            else:
                connection.execute("UPDATE patchcore_samples SET status = 'pending_review', row_version = row_version + 1 WHERE sample_id = ?", (sample_id,))
                _event(connection, sample_id, "REVIEW_STARTED", "quality_checked", "pending_review", actor_id, {
                    "automatic_label": False, "quality_warning": quality.get("status") == "warning",
                    "eligibility_blockers": exclusion_reasons,
                }, now)
            _assign_duplicate_group(connection, duplicate["sample_ids"], duplicate_group)
            row = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
        return _sample(row, warnings=warnings, duplicate_sample_ids=duplicate["sample_ids"])
    except Exception:
        shutil.rmtree(sample_dir, ignore_errors=True)
        raise


def preflight_sample_upload(
    *,
    file_bytes: bytes,
    filename: str,
    content_type: str | None,
) -> tuple[Image.Image | None, dict[str, Any], image_quality_runtime.QualityRuntimeOutcome]:
    """Evaluate one sample without filesystem or database side effects."""
    validation_error = validate_image_upload(content_type, file_bytes)
    decoded, quality = image_quality_service.decode_and_assess_image(file_bytes, content_type=content_type)
    quality_v1 = image_quality_runtime.evaluate_for_runtime(
        decoded if decoded is not None else file_bytes,
        profile="patchcore_samples",
        metadata={"filename": Path(filename or "image").name, "content_type": content_type, "source": "patchcore_sample_upload"},
        file_size_bytes=len(file_bytes),
        safe_to_continue=decoded is not None,
    )
    if quality_v1.inference_blocked:
        if decoded is not None:
            decoded.close()
        raise PatchCoreSampleQualityBlocked(quality_v1)
    if validation_error:
        if decoded is not None:
            decoded.close()
        raise PatchCoreSampleError(validation_error)
    if len(file_bytes) > MAX_IMAGE_BYTES:
        if decoded is not None:
            decoded.close()
        raise PatchCoreSampleError("图片超过上传大小限制。")
    return decoded, quality, quality_v1


def list_samples(
    *, status: str | None = None, whole_image_label: str | None = None, source_type: str | None = None,
    material_type: str | None = None, process_type: str | None = None, quality_status: str | None = None,
    intended_usage: str | None = None, batch_id: str | None = None, limit: int = 50, offset: int = 0,
) -> dict[str, Any]:
    if status and status not in VALID_STATUSES:
        raise PatchCoreSampleError("status筛选值不合法。")
    if whole_image_label and whole_image_label not in VALID_LABELS:
        raise PatchCoreSampleError("whole_image_label筛选值不合法。")
    if source_type and source_type not in VALID_SOURCE_TYPES:
        raise PatchCoreSampleError("source_type筛选值不合法。")
    if intended_usage and intended_usage not in VALID_USAGES:
        raise PatchCoreSampleError("intended_usage筛选值不合法。")
    limit, offset = min(max(int(limit), 1), 200), max(int(offset), 0)
    clauses, params = [], []
    if not status:
        clauses.append("status != 'archived'")
    for column, value in (
        ("status", status), ("whole_image_label", whole_image_label), ("source_type", source_type),
        ("material_type", material_type), ("process_type", process_type), ("quality_status", quality_status),
        ("intended_usage", intended_usage), ("batch_id", batch_id),
    ):
        if value:
            clauses.append(f"{column} = ?")
            params.append(value)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection() as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM patchcore_samples{where}", tuple(params)).fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM patchcore_samples{where} ORDER BY created_at DESC, sample_id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
    return {"items": [_sample(row, compact=True) for row in rows], "total": total, "limit": limit, "offset": offset}


def get_sample(sample_id: str) -> dict[str, Any]:
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
    if not row:
        raise PatchCoreSampleNotFoundError("PatchCore样本不存在。")
    return _sample(row)


def list_events(sample_id: str) -> list[dict[str, Any]]:
    get_sample(sample_id)
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM patchcore_sample_events WHERE sample_id = ? ORDER BY rowid", (sample_id,)).fetchall()
    return [_event_value(row) for row in rows]


def restore_public_license_review_samples(*, dry_run: bool = True) -> dict[str, Any]:
    """Restore legacy license-blocked uploads to review without granting dataset eligibility."""
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT * FROM patchcore_samples
               WHERE status = 'excluded' AND whole_image_label = 'unreviewed'
                 AND source_type = 'public_dataset' AND asset_role = 'original_image'
                 AND quality_status IN ('pass', 'warning') AND reviewed_at IS NULL
               ORDER BY created_at, sample_id"""
        ).fetchall()
        candidates = [row for row in rows if _is_legacy_public_license_exclusion(connection, row)]
        items = [
            {
                "sample_id": row["sample_id"],
                "original_filename": row["original_filename"],
                "quality_status": row["quality_status"],
                "reason_codes": [PUBLIC_LICENSE_BLOCKER],
                "from_status": "excluded",
                "to_status": "pending_review",
            }
            for row in candidates
        ]
        restored_ids: list[str] = []
        if not dry_run:
            for row in candidates:
                now = _now()
                cursor = connection.execute(
                    """UPDATE patchcore_samples
                       SET status = 'pending_review', intended_usage = 'unassigned',
                           inclusion_status = 'excluded', updated_at = ?, row_version = row_version + 1
                       WHERE sample_id = ? AND row_version = ? AND status = 'excluded'""",
                    (now, row["sample_id"], row["row_version"]),
                )
                if cursor.rowcount != 1:
                    raise PatchCoreSampleConflictError(f"样本{row['sample_id']}状态已发生变化，修复已中止。")
                _event(
                    connection, row["sample_id"], "SAMPLE_RESTORED_AFTER_ROUTING_FIX",
                    "excluded", "pending_review", None,
                    {
                        "reason_codes": [PUBLIC_LICENSE_BLOCKER],
                        "license_block_preserved": True,
                        "inclusion_status": "excluded",
                        "intended_usage": "unassigned",
                    }, now,
                )
                restored_ids.append(row["sample_id"])
    return {
        "dry_run": dry_run,
        "candidate_count": len(items),
        "restored_count": len(restored_ids),
        "candidate_sample_ids": [item["sample_id"] for item in items],
        "restored_sample_ids": restored_ids,
        "items": items,
    }


def submit_review(
    sample_id: str, *, whole_image_label: str, intended_usage: str, review_note: str,
    known_anomaly_class: str | None = None, anomaly_is_local: bool | None = None,
    confirmed_manual_whole_image_review: bool, confirmed_not_based_on_model_absence: bool,
    confirmed_not_based_on_instance_false_positive: bool, actor_id: str | None,
    expected_row_version: int,
) -> dict[str, Any]:
    if whole_image_label not in {"good", "anomaly", "uncertain"}:
        raise PatchCoreSampleError("整图标签不合法。")
    _validate_usage(whole_image_label, intended_usage)
    note = _required(review_note, "review_note")
    if not confirmed_manual_whole_image_review:
        raise PatchCoreSampleError("必须确认整图人工审核。")
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
        if not row:
            raise PatchCoreSampleNotFoundError("PatchCore样本不存在。")
        if row["status"] != "pending_review":
            raise PatchCoreSampleConflictError("仅pending_review样本可以提交整图审核。")
        if int(row["row_version"]) != int(expected_row_version):
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        if whole_image_label == "good":
            _validate_good(row, note, confirmed_not_based_on_model_absence, confirmed_not_based_on_instance_false_positive)
        if whole_image_label == "anomaly" and not note:
            raise PatchCoreSampleError("anomaly结论必须填写review_note。")
        if whole_image_label != "anomaly" and (known_anomaly_class or anomaly_is_local is not None):
            raise PatchCoreSampleError("异常类别和局部标记仅用于anomaly结论。")
        conflict = _label_conflict(connection, row, whole_image_label)
        if conflict:
            raise PatchCoreSampleConflictError("重复原图已有不同整图标签；请人工处理，当前样本不能进入正式数据版本。")
        exclusion = _review_exclusion_reasons(row, whole_image_label)
        inclusion_status = "excluded" if exclusion or intended_usage == "excluded" or whole_image_label == "uncertain" else "eligible"
        if intended_usage == "excluded" and "USAGE_EXCLUDED" not in exclusion:
            exclusion.append("USAGE_EXCLUDED")
        now = _now()
        cursor = connection.execute(
            """UPDATE patchcore_samples SET status = 'reviewed', whole_image_label = ?, intended_usage = ?,
                known_anomaly_class = ?, anomaly_is_local = ?, review_note = ?, reviewed_at = ?,
                inclusion_status = ?, exclusion_reasons_json = ?, conflict_status = 'none', conflict_reasons_json = '[]',
                updated_at = ?, row_version = row_version + 1
                WHERE sample_id = ? AND status = 'pending_review' AND row_version = ?""",
            (whole_image_label, intended_usage, _nullable(known_anomaly_class), None if anomaly_is_local is None else int(anomaly_is_local),
             note, now, inclusion_status, _dump(sorted(set(exclusion))), now, sample_id, expected_row_version),
        )
        if cursor.rowcount != 1:
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        event_type = {"good": "LABELED_GOOD", "anomaly": "LABELED_ANOMALY", "uncertain": "LABELED_UNCERTAIN"}[whole_image_label]
        _event(connection, sample_id, event_type, "pending_review", "reviewed", actor_id, {
            "label_scope": "whole_image", "whole_image_label": whole_image_label,
            "intended_usage": intended_usage, "known_anomaly_class": _nullable(known_anomaly_class),
            "anomaly_is_local": anomaly_is_local, "model_generated_label": False,
        }, now)
        _refresh_duplicate_conflicts(connection, updated_sample_id=sample_id, duplicate_group=row["duplicate_group"])
        updated = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
    return _sample(updated)


def request_rereview(sample_id: str, *, reason: str, actor_id: str | None, expected_row_version: int) -> dict[str, Any]:
    """Reopen one reviewed sample while preserving its previous conclusion in the audit trail."""
    rereview_reason = _required(reason, "reason")
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
        if not row:
            raise PatchCoreSampleNotFoundError("PatchCore样本不存在。")
        if row["status"] != "reviewed":
            raise PatchCoreSampleConflictError("仅已审核样本可以发起重新审核。")
        if int(row["row_version"]) != int(expected_row_version):
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        preserved_reasons = [
            item for item in _load(row["exclusion_reasons_json"], [])
            if item not in {"UNCERTAIN_NOT_FORMAL_DATA", "USAGE_EXCLUDED"}
        ]
        inclusion_status = "excluded" if preserved_reasons else "pending_review"
        now = _now()
        cursor = connection.execute(
            """UPDATE patchcore_samples
               SET status = 'pending_review', whole_image_label = 'unreviewed', intended_usage = 'unassigned',
                   known_anomaly_class = NULL, anomaly_is_local = NULL, review_note = NULL, reviewed_at = NULL,
                   inclusion_status = ?, exclusion_reasons_json = ?, conflict_status = 'none', conflict_reasons_json = '[]',
                   updated_at = ?, row_version = row_version + 1
               WHERE sample_id = ? AND status = 'reviewed' AND row_version = ?""",
            (inclusion_status, _dump(sorted(set(preserved_reasons))), now, sample_id, expected_row_version),
        )
        if cursor.rowcount != 1:
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        _event(connection, sample_id, "REREVIEW_REQUESTED", "reviewed", "pending_review", actor_id, {
            "reason": rereview_reason[:2000],
            "previous_whole_image_label": row["whole_image_label"],
            "previous_intended_usage": row["intended_usage"],
            "previous_review_note": row["review_note"],
            "previous_reviewed_at": row["reviewed_at"],
            "preserved_exclusion_reasons": sorted(set(preserved_reasons)),
        }, now)
        _refresh_duplicate_conflicts(connection, updated_sample_id=sample_id, duplicate_group=row["duplicate_group"])
        updated = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
    return _sample(updated)


def exclude_sample(sample_id: str, *, reason: str, actor_id: str | None, expected_row_version: int) -> dict[str, Any]:
    note = _required(reason, "reason")
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
        if not row:
            raise PatchCoreSampleNotFoundError("PatchCore样本不存在。")
        if row["status"] not in {"quality_checked", "pending_review"}:
            raise PatchCoreSampleConflictError("当前状态不能执行排除。")
        if int(row["row_version"]) != int(expected_row_version):
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        reasons = _load(row["exclusion_reasons_json"], []) + ["MANUAL_EXCLUSION"]
        now = _now()
        cursor = connection.execute(
            "UPDATE patchcore_samples SET status = 'excluded', intended_usage = 'excluded', inclusion_status = 'excluded', exclusion_reasons_json = ?, review_note = ?, updated_at = ?, row_version = row_version + 1 WHERE sample_id = ? AND row_version = ?",
            (_dump(sorted(set(reasons))), note, now, sample_id, expected_row_version),
        )
        if cursor.rowcount != 1:
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        _event(connection, sample_id, "SAMPLE_EXCLUDED", row["status"], "excluded", actor_id, {"reason": note[:500]}, now)
        updated = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
    return _sample(updated)


def archive_sample(sample_id: str, *, note: str, actor_id: str | None, expected_row_version: int) -> dict[str, Any]:
    archive_note = _required(note, "note")
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
        if not row:
            raise PatchCoreSampleNotFoundError("PatchCore样本不存在。")
        if row["status"] not in {"pending_review", "reviewed", "excluded"}:
            raise PatchCoreSampleConflictError("仅待审核、已审核或已排除样本可以归档。")
        if int(row["row_version"]) != int(expected_row_version):
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        now = _now()
        cursor = connection.execute(
            "UPDATE patchcore_samples SET status = 'archived', inclusion_status = 'excluded', archived_at = ?, updated_at = ?, row_version = row_version + 1 WHERE sample_id = ? AND row_version = ?",
            (now, now, sample_id, expected_row_version),
        )
        if cursor.rowcount != 1:
            raise PatchCoreSampleConflictError("样本状态已发生变化，请刷新后重新操作。")
        _event(connection, sample_id, "SAMPLE_ARCHIVED", row["status"], "archived", actor_id, {"note": archive_note[:500]}, now)
        updated = connection.execute("SELECT * FROM patchcore_samples WHERE sample_id = ?", (sample_id,)).fetchone()
    return _sample(updated)


def get_summary() -> dict[str, Any]:
    config = load_sample_config()["readiness"]
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM patchcore_samples WHERE status != 'archived'").fetchall()
    items = [_sample(row, compact=True) for row in rows]
    reviewed = [item for item in items if item["status"] == "reviewed"]
    eligible = [item for item in reviewed if item["inclusion_status"] == "eligible" and item["conflict_status"] == "none"]
    usage = Counter(item["intended_usage"] for item in eligible)
    labels = Counter(item["whole_image_label"] for item in reviewed)
    missing = sum(_metadata_missing(item) for item in eligible)
    missing_ratio = missing / len(eligible) if eligible else 1.0
    source_groups = {item.get("batch_id") or item.get("source_group") for item in eligible if item.get("batch_id") or item.get("source_group")}
    source_ready = len(source_groups) >= int(config["minimum_source_groups"])
    metadata_ready = missing_ratio <= float(config["maximum_missing_metadata_ratio"])
    conflict_count = sum(item["conflict_status"] != "none" for item in items)
    duplicate_groups = {item["duplicate_group"] for item in items if item.get("duplicate_group")}
    ready_training = usage["training_good"] >= int(config["minimum_train_good"]) and source_ready and metadata_ready and conflict_count == 0
    ready_threshold = usage["validation_good"] >= int(config["minimum_validation_good"]) and usage["validation_anomaly"] >= int(config["minimum_validation_anomaly"]) and source_ready and metadata_ready and conflict_count == 0
    ready_test = usage["test_good"] >= int(config["minimum_test_good"]) and usage["test_anomaly"] >= int(config["minimum_test_anomaly"]) and source_ready and metadata_ready and conflict_count == 0
    blockers = []
    if usage["training_good"] < int(config["minimum_train_good"]): blockers.append("INSUFFICIENT_TRAINING_GOOD")
    if usage["validation_good"] < int(config["minimum_validation_good"]): blockers.append("INSUFFICIENT_VALIDATION_GOOD")
    if usage["validation_anomaly"] < int(config["minimum_validation_anomaly"]): blockers.append("INSUFFICIENT_VALIDATION_ANOMALY")
    if usage["test_good"] < int(config["minimum_test_good"]): blockers.append("INSUFFICIENT_TEST_GOOD")
    if usage["test_anomaly"] < int(config["minimum_test_anomaly"]): blockers.append("INSUFFICIENT_TEST_ANOMALY")
    if not source_ready: blockers.append("INSUFFICIENT_SOURCE_GROUPS")
    if not metadata_ready: blockers.append("MISSING_METADATA_RATIO_TOO_HIGH")
    if conflict_count: blockers.append("UNRESOLVED_SAMPLE_CONFLICTS")
    return {
        "total_samples": len(items), "reviewed_good": labels["good"], "reviewed_anomaly": labels["anomaly"],
        "reviewed_uncertain": labels["uncertain"], "excluded": sum(item["status"] == "excluded" or item["inclusion_status"] == "excluded" for item in items),
        "training_good_candidates": usage["training_good"], "validation_good_candidates": usage["validation_good"],
        "validation_anomaly_candidates": usage["validation_anomaly"], "test_good_candidates": usage["test_good"],
        "test_anomaly_candidates": usage["test_anomaly"], "metadata_missing_count": missing,
        "metadata_missing_ratio": round(missing_ratio, 4), "source_group_count": len(source_groups),
        "duplicate_group_count": len(duplicate_groups), "conflict_count": conflict_count,
        "ready_for_training": ready_training, "ready_for_threshold_calibration": ready_threshold,
        "ready_for_independent_test": ready_test, "blocking_reasons": blockers,
        "minimums": dict(config),
        "boundary_statement": "达到最低数量只表示可以开始实验，不表示数据具有充分代表性。",
    }


def _validate_good(row: sqlite3.Row, note: str, no_model_absence: bool, no_false_positive: bool) -> None:
    if row["quality_status"] == "reject":
        raise PatchCoreSampleError("quality reject样本不能标为good。")
    if row["label_scope"] != "whole_image":
        raise PatchCoreSampleError("good必须是whole_image范围。")
    if len(note.strip()) < 8:
        raise PatchCoreSampleError("good的review_note必须说明审核范围。")
    if row["asset_role"] != "original_image":
        raise PatchCoreSampleError("非原图不能标为good。")
    if row["source_type"] == "synthetic_test":
        raise PatchCoreSampleError("synthetic_test不能标为正式good候选。")
    if row["conflict_status"] == "confirmed":
        raise PatchCoreSampleConflictError("存在来源或标签冲突，不能标为good。")
    if not no_model_absence or not no_false_positive:
        raise PatchCoreSampleError("good不能仅依据YOLO无检测或检测框false_positive。")


def _validate_usage(label: str, usage: str) -> None:
    if usage not in VALID_USAGES:
        raise PatchCoreSampleError("intended_usage不合法。")
    allowed = GOOD_USAGES if label == "good" else ANOMALY_USAGES if label == "anomaly" else UNCERTAIN_USAGES
    if usage not in allowed:
        raise PatchCoreSampleError("intended_usage与整图标签不一致。")


def _review_exclusion_reasons(row: sqlite3.Row, label: str) -> list[str]:
    reasons = list(_load(row["exclusion_reasons_json"], []))
    if label == "uncertain": reasons.append("UNCERTAIN_NOT_FORMAL_DATA")
    if row["source_type"] == "synthetic_test": reasons.append("SYNTHETIC_TEST_NOT_FORMAL_CANDIDATE")
    if row["asset_role"] != "original_image": reasons.append("NOT_ORIGINAL_IMAGE")
    if row["quality_status"] == "reject": reasons.append("QUALITY_REJECT")
    return sorted(set(reasons))


def _review_blocking_reasons(exclusion_reasons: list[str]) -> list[str]:
    """Reasons that prevent human review, rather than only formal dataset inclusion."""
    return [reason for reason in exclusion_reasons if reason != PUBLIC_LICENSE_BLOCKER]


def _is_legacy_public_license_exclusion(connection: sqlite3.Connection, row: sqlite3.Row) -> bool:
    if _load(row["exclusion_reasons_json"], []) != [PUBLIC_LICENSE_BLOCKER]:
        return False
    if row["inclusion_status"] != "excluded" or row["intended_usage"] != "excluded":
        return False
    license_value = _load(row["license_json"], {})
    if license_value.get("status") != "license_unknown":
        return False
    event = connection.execute(
        """SELECT payload_json FROM patchcore_sample_events
           WHERE sample_id = ? AND event_type = 'SAMPLE_EXCLUDED'
           ORDER BY rowid DESC LIMIT 1""",
        (row["sample_id"],),
    ).fetchone()
    return bool(event and _load(event["payload_json"], {}).get("reason_codes") == [PUBLIC_LICENSE_BLOCKER])


def _duplicate_context(connection: sqlite3.Connection, digest: str, perceptual_hash: str | None) -> dict[str, Any]:
    rows = connection.execute("SELECT sample_id, image_sha256, perceptual_hash, duplicate_group, status, whole_image_label FROM patchcore_samples WHERE status != 'archived'").fetchall()
    matches = []
    for row in rows:
        exact = row["image_sha256"] == digest
        near = bool(perceptual_hash and row["perceptual_hash"] and _hamming(perceptual_hash, row["perceptual_hash"]) <= _phash_threshold())
        if exact or near:
            matches.append(row)
    group = next((row["duplicate_group"] for row in matches if row["duplicate_group"]), None)
    if not group and matches:
        group = f"PCD_{uuid.uuid4().hex[:12].upper()}"
    reviewed_labels = sorted({row["whole_image_label"] for row in matches if row["status"] == "reviewed" and row["whole_image_label"] != "uncertain"})
    return {"sample_ids": [row["sample_id"] for row in matches], "duplicate_group": group, "reviewed_labels": reviewed_labels}


def _validate_source_context(
    connection: sqlite3.Connection, *, source_type: str, source_case_id: str | None,
    uploaded_sha256: str, license_value: dict[str, Any],
) -> dict[str, Any]:
    if source_type == "public_dataset" and not license_value.get("status"):
        raise PatchCoreSampleError("public_dataset必须记录许可证状态。")
    if source_type != "formal_case":
        return {}
    case_id = _required(source_case_id, "formal_case的source_case_id")
    row = connection.execute(
        "SELECT case_id, record_id, source_image_ref, review_conclusion_json FROM cases WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    if not row:
        raise PatchCoreSampleError("引用的formal_case不存在。")
    conclusion = _load(row["review_conclusion_json"], {})
    if not conclusion:
        raise PatchCoreSampleError("formal_case缺少可追溯人工结论。")
    source_ref = str(row["source_image_ref"] or "").strip()
    if not source_ref:
        raise PatchCoreSampleError("formal_case缺少原始图像引用。")
    if source_ref.startswith("/storage/"):
        source_path = PROJECT_ROOT / source_ref.lstrip("/")
        if source_path.is_file() and hashlib.sha256(source_path.read_bytes()).hexdigest() != uploaded_sha256:
            raise PatchCoreSampleError("上传图像与formal_case原始来源不一致。")
    return {"record_id": row["record_id"]}


def _assign_duplicate_group(connection: sqlite3.Connection, sample_ids: list[str], group: str | None) -> None:
    if not group or not sample_ids:
        return
    placeholders = ",".join("?" for _ in sample_ids)
    connection.execute(
        f"UPDATE patchcore_samples SET duplicate_group = COALESCE(duplicate_group, ?), updated_at = ?, row_version = row_version + 1 WHERE sample_id IN ({placeholders}) AND duplicate_group IS NULL",
        (group, _now(), *sample_ids),
    )


def _label_conflict(connection: sqlite3.Connection, row: sqlite3.Row, proposed: str) -> bool:
    if not row["duplicate_group"]:
        return False
    labels = {
        item[0] for item in connection.execute(
            "SELECT whole_image_label FROM patchcore_samples WHERE duplicate_group = ? AND sample_id != ? AND status = 'reviewed' AND whole_image_label != 'uncertain'",
            (row["duplicate_group"], row["sample_id"]),
        ).fetchall()
    }
    return bool(labels and proposed not in labels)


def _refresh_duplicate_conflicts(connection: sqlite3.Connection, *, updated_sample_id: str, duplicate_group: str | None) -> None:
    if not duplicate_group:
        return
    rows = connection.execute(
        "SELECT sample_id, status, whole_image_label FROM patchcore_samples WHERE duplicate_group = ? AND status != 'archived'",
        (duplicate_group,),
    ).fetchall()
    labels = {row["whole_image_label"] for row in rows if row["status"] == "reviewed" and row["whole_image_label"] != "uncertain"}
    if len(labels) > 1:
        connection.execute(
            "UPDATE patchcore_samples SET conflict_status = 'confirmed', conflict_reasons_json = ?, inclusion_status = 'conflict', updated_at = ?, row_version = row_version + 1 WHERE duplicate_group = ? AND conflict_status != 'confirmed'",
            (_dump(["DUPLICATE_LABEL_CONFLICT"]), _now(), duplicate_group),
        )
        return
    for item in rows:
        if item["sample_id"] == updated_sample_id or item["status"] == "reviewed":
            continue
        connection.execute(
            "UPDATE patchcore_samples SET conflict_status = 'potential', conflict_reasons_json = ?, updated_at = ?, row_version = row_version + 1 WHERE sample_id = ? AND conflict_status != 'potential'",
            (_dump(["DUPLICATE_REVIEW_REQUIRED"]), _now(), item["sample_id"]),
        )


def _sample(row: sqlite3.Row, *, compact: bool = False, warnings: list[str] | None = None, duplicate_sample_ids: list[str] | None = None) -> dict[str, Any]:
    item = dict(row)
    item.pop("image_path", None)
    for source, target, default in (
        ("license_json", "license", {}), ("quality_json", "quality", {}),
        ("exclusion_reasons_json", "exclusion_reasons", []), ("conflict_reasons_json", "conflict_reasons", []),
    ):
        item[target] = _load(item.pop(source, None), default)
    item["anomaly_is_local"] = None if item.get("anomaly_is_local") is None else bool(item["anomaly_is_local"])
    item["label_scope"] = "whole_image"
    if compact:
        item.pop("quality", None)
        item.pop("license", None)
    if warnings is not None: item["upload_warnings"] = warnings
    if duplicate_sample_ids is not None: item["duplicate_sample_ids"] = duplicate_sample_ids
    return item


def _event(connection: sqlite3.Connection, sample_id: str, event_type: str, from_status: str | None, to_status: str | None, actor_id: str | None, payload: dict[str, Any], created_at: str) -> None:
    connection.execute(
        "INSERT INTO patchcore_sample_events (event_id, sample_id, event_type, from_status, to_status, actor_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (f"PCSE_{uuid.uuid4().hex[:14].upper()}", sample_id, event_type, from_status, to_status, _nullable(actor_id), _dump(payload), created_at),
    )


def _event_value(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["payload"] = _load(item.pop("payload_json", None), {})
    return item


def _metadata_missing(item: dict[str, Any]) -> bool:
    return any(not item.get(field) for field in ("batch_id", "production_line", "acquisition_device", "camera_position", "illumination"))


def _normalize_license(value: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"status": "license_unknown", "competition_display": "unknown", "redistribution": "unknown", "commercial_use": "unknown"}
    allowed = {"status", "name", "source_url", "competition_display", "redistribution", "commercial_use"}
    result = {key: str(item).strip() for key, item in value.items() if key in allowed and item not in {None, ""}}
    result.setdefault("status", "license_unknown")
    return result


def _average_hash(image: Image.Image, size: int = 8) -> str:
    resized = image.convert("L").resize((size, size))
    getter = getattr(resized, "get_flattened_data", None)
    pixels = list(getter() if getter else resized.getdata())
    average = sum(pixels) / len(pixels)
    bits = "".join("1" if value >= average else "0" for value in pixels)
    return f"{int(bits, 2):0{(len(bits) + 3) // 4}x}"


def _hamming(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count() if len(left) == len(right) else 10_000


def _phash_threshold() -> int:
    return int(load_sample_config().get("deduplication", {}).get("maximum_hamming_distance", 4))


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"} else ".png"


def _required(value: str | None, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise PatchCoreSampleError(f"{field}不得为空。")
    return text


def _nullable(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load(value: str | None, default: Any) -> Any:
    try:
        parsed = json.loads(value) if value else default
        return parsed if isinstance(parsed, type(default)) else default
    except (json.JSONDecodeError, TypeError):
        return default


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
