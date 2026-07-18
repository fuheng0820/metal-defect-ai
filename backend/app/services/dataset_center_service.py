"""Dataset Center V1 domain service.

The service never trains models, copies source datasets, or accepts executable input.
All filesystem references are relative to one configured asset root.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from PIL import Image

from backend.app.database.sqlite import get_connection
from backend.app.utils.paths import PROJECT_ROOT, STORAGE_DIR


TASK_TYPES = {"classification", "detection", "segmentation", "anomaly_detection"}
SOURCE_TYPES = {"external_dataset", "inference_record", "review_task", "case_candidate", "formal_case", "patchcore_sample", "manual_import"}
VALID_SPLITS = {"train", "validation", "threshold_calibration", "test", "holdout", "excluded"}
PRODUCTION_LICENSES = {"license_verified", "internal_authorized", "internal_authorised"}
BLOCKED_QUALITY = {"reject", "failed", "technical_blocked", "blocked"}
DERIVED_ASSET_MARKERS = {"mask", "overlay", "heatmap", "report", "result", "prediction"}


class DatasetCenterError(RuntimeError):
    status_code = 422


class NotFoundError(DatasetCenterError):
    status_code = 404


class ConflictError(DatasetCenterError):
    status_code = 409


class ValidationError(DatasetCenterError):
    status_code = 422


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16].upper()}"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _loads(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return fallback


def _asset_root() -> Path:
    return Path(os.getenv("MATERIALINSPECT_DATASET_ASSET_ROOT", str(PROJECT_ROOT))).resolve()


def _manifest_root() -> Path:
    return Path(os.getenv("MATERIALINSPECT_DATASET_MANIFEST_ROOT", str(STORAGE_DIR / "dataset_manifests"))).resolve()


def _controlled_import_root() -> Path:
    return Path(os.getenv("MATERIALINSPECT_DATASET_IMPORT_ROOT", str(STORAGE_DIR / "dataset_import_manifests"))).resolve()


def _safe_relative(value: str, *, field: str = "path") -> str:
    normalized = value.replace("\\", "/").lstrip("/")
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts or ":" in normalized:
        raise ValidationError(f"{field} must be a controlled relative path")
    return path.as_posix()


def _resolve_asset(relative_path: str) -> Path:
    relative = _safe_relative(relative_path, field="asset path")
    target = (_asset_root() / Path(relative)).resolve()
    try:
        target.relative_to(_asset_root())
    except ValueError as exc:
        raise ValidationError("asset path escapes the controlled root") from exc
    return target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _average_hash(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            pixels = list(image.convert("L").resize((9, 8)).getdata())
        bits = 0
        for row in range(8):
            for column in range(8):
                if pixels[row * 9 + column] > pixels[row * 9 + column + 1]:
                    bits |= 1 << (row * 8 + column)
        return f"{bits:016x}"
    except Exception:
        return None


def _hash_distance(left: str | None, right: str | None) -> int:
    if not left or not right or len(left) != len(right):
        return 10_000
    try:
        return (int(left, 16) ^ int(right, 16)).bit_count()
    except ValueError:
        return 10_000


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    result = dict(row)
    for key in list(result):
        if key.endswith("_json"):
            result[key[:-5]] = _loads(result.pop(key), [] if key in {"material_scope_json", "class_labels_json", "bbox_annotations_json", "mask_annotations_json", "exclusion_reasons_json", "warnings_json"} else {})
    if "id" in result:
        result.setdefault("dataset_id", result["id"])
    if "provisional" in result:
        result["provisional"] = bool(result["provisional"])
    result.pop("dataset_path", None)
    result["versioning_status"] = "versioned" if result.get("latest_version_id") else "legacy/unversioned"
    return result


def _event(connection: sqlite3.Connection, dataset_id: str, event_type: str, actor: str, payload: dict[str, Any] | None = None, version_id: str | None = None) -> None:
    safe = payload or {}
    forbidden = {"path", "absolute_path", "api_key", "secret", "image"}
    if any(key.lower() in forbidden for key in safe):
        raise ValidationError("event payload contains a forbidden field")
    connection.execute(
        "INSERT INTO dataset_events(event_id,dataset_id,dataset_version_id,event_type,actor,payload_json,created_at) VALUES(?,?,?,?,?,?,?)",
        (_id("DSE"), dataset_id, version_id, event_type, actor, _json(safe), _now()),
    )


def list_datasets_v1(*, filters: dict[str, Any] | None = None, limit: int = 100, offset: int = 0, paged: bool = False) -> list[dict[str, Any]] | dict[str, Any]:
    filters=filters or {};clauses=[];params:list[Any]=[]
    for key in ("status","task_type","license_status","source_type"):
        if filters.get(key): clauses.append(f"d.{key}=?");params.append(filters[key])
    if filters.get("search"):
        clauses.append("(LOWER(d.name) LIKE ? OR LOWER(d.id) LIKE ?)");needle=f"%{str(filters['search']).lower()}%";params.extend([needle,needle])
    where=" WHERE "+" AND ".join(clauses) if clauses else ""
    with get_connection() as connection:
        total=connection.execute(f"SELECT COUNT(*) FROM datasets d{where}",tuple(params)).fetchone()[0]
        rows = connection.execute(f"""SELECT d.*,(SELECT COUNT(*) FROM dataset_versions v WHERE v.dataset_id=d.id) AS version_count
            FROM datasets d{where} ORDER BY d.updated_at DESC,d.created_at DESC,d.id LIMIT ? OFFSET ?""",tuple(params+[min(max(limit,1),500),max(offset,0)])).fetchall()
    items=[_row(item) for item in rows]  # type: ignore[misc]
    return {"items":items,"total":total,"limit":min(max(limit,1),500),"offset":max(offset,0)} if paged else items


def get_dataset_v1(dataset_id: str) -> dict[str, Any]:
    with get_connection() as connection:
        result = _row(connection.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone())
    if not result:
        raise NotFoundError("dataset not found")
    return result


def create_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    if payload["task_type"] not in TASK_TYPES:
        raise ValidationError("unsupported task type")
    dataset_id, timestamp = _id("DS"), _now()
    try:
        with get_connection() as connection:
            connection.execute(
                """INSERT INTO datasets(id,name,task_type,image_count,class_count,annotation_status,created_at,dataset_path,
                description,material_scope_json,source_type,license_status,defect_taxonomy_version,status,updated_at,created_by,row_version,extensions_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (dataset_id, payload["name"], payload["task_type"], 0, 0, "unversioned", timestamp, "", payload.get("description", ""),
                 _json(payload.get("material_scope", [])), payload["source_type"], payload["license_status"], payload.get("defect_taxonomy_version", "unversioned"),
                 "draft", timestamp, payload.get("created_by", "admin"), 1, _json(payload.get("extensions", {}))),
            )
            _event(connection, dataset_id, "DATASET_CREATED", payload.get("created_by", "admin"), {"task_type": payload["task_type"]})
    except sqlite3.IntegrityError as exc:
        raise ConflictError("an active dataset with this name already exists") from exc
    return get_dataset_v1(dataset_id)


def update_dataset(dataset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    current = get_dataset_v1(dataset_id)
    if current.get("status") == "archived":
        raise ConflictError("archived dataset is read-only")
    updates: list[str] = []
    params: list[Any] = []
    mapping = {"description": "description", "material_scope": "material_scope_json", "defect_taxonomy_version": "defect_taxonomy_version", "extensions": "extensions_json"}
    for field, column in mapping.items():
        if payload.get(field) is not None:
            updates.append(f"{column}=?")
            params.append(_json(payload[field]) if field in {"material_scope", "extensions"} else payload[field])
    if not updates:
        return current
    updates.extend(["updated_at=?", "row_version=row_version+1"])
    params.extend([_now(), dataset_id, payload["expected_row_version"]])
    with get_connection() as connection:
        cursor = connection.execute(f"UPDATE datasets SET {','.join(updates)} WHERE id=? AND row_version=? AND status!='archived'", params)
        if cursor.rowcount != 1:
            raise ConflictError("dataset row_version conflict")
        _event(connection, dataset_id, "DATASET_UPDATED", payload.get("actor", "admin"), {"fields": sorted(field for field in mapping if payload.get(field) is not None)})
    return get_dataset_v1(dataset_id)


def archive_dataset(dataset_id: str, expected_row_version: int, actor: str) -> dict[str, Any]:
    get_dataset_v1(dataset_id)
    with get_connection() as connection:
        cursor = connection.execute("UPDATE datasets SET status='archived',updated_at=?,row_version=row_version+1 WHERE id=? AND row_version=? AND status!='archived'", (_now(), dataset_id, expected_row_version))
        if cursor.rowcount != 1:
            raise ConflictError("dataset row_version conflict or already archived")
        _event(connection, dataset_id, "DATASET_ARCHIVED", actor)
    return get_dataset_v1(dataset_id)


def list_items(dataset_id: str, *, limit: int = 200, offset: int = 0, filters: dict[str, Any] | None = None,
               paged: bool = False) -> list[dict[str, Any]] | dict[str, Any]:
    get_dataset_v1(dataset_id)
    filters=filters or {};clauses=["dataset_id=?"];params:list[Any]=[dataset_id]
    for key in ("eligibility","quality_status","review_status","license_status","source_entity_type"):
        if filters.get(key): clauses.append(f"{key}=?");params.append(filters[key])
    if filters.get("label"): clauses.append("class_labels_json LIKE ?");params.append(f"%{filters['label']}%")
    if filters.get("group"):
        clauses.append("(lineage_group LIKE ? OR duplicate_group LIKE ?)");needle=f"%{filters['group']}%";params.extend([needle,needle])
    where=" AND ".join(clauses)
    with get_connection() as connection:
        total=connection.execute(f"SELECT COUNT(*) FROM dataset_items WHERE {where}",tuple(params)).fetchone()[0]
        rows = connection.execute(f"SELECT * FROM dataset_items WHERE {where} ORDER BY created_at,item_id LIMIT ? OFFSET ?",tuple(params+[min(limit,1000),max(offset,0)])).fetchall()
    items=[_row(item) for item in rows]  # type: ignore[misc]
    return {"items":items,"total":total,"limit":min(limit,1000),"offset":max(offset,0)} if paged else items


def _gc10_candidates(limit: int) -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "data" / "gc10-det"
    names = [line.strip() for line in (root / "names.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        for image in sorted((root / split / "images").glob("*")):
            label = root / split / "labels" / f"{image.stem}.txt"
            boxes, labels = [], set()
            if label.is_file():
                for line in label.read_text(encoding="utf-8").splitlines():
                    values = line.split()
                    if len(values) == 5:
                        class_id = int(values[0]); labels.add(names[class_id] if class_id < len(names) else str(class_id))
                        boxes.append({"class_id": class_id, "class_name": names[class_id] if class_id < len(names) else str(class_id), "format": "yolo_cxcywh_normalized", "coordinates": [float(v) for v in values[1:]]})
            relative_image = image.resolve().relative_to(_asset_root()).as_posix()
            relative_label = label.resolve().relative_to(_asset_root()).as_posix() if label.is_file() else None
            candidates.append({"source_entity_type": "external_dataset", "source_entity_id": f"gc10:{split}:{image.name}", "original_asset_id": f"gc10:{image.name}",
                "image_relative_path": relative_image, "annotation_relative_path": relative_label, "label_type": "bbox", "class_labels": sorted(labels), "bbox_annotations": boxes,
                "mask_annotations": [], "whole_image_label": None, "quality_status": "legacy_only", "review_status": "source_annotation", "license_status": "license_unknown",
                "lineage_group": f"gc10:{image.stem}", "duplicate_group": None, "batch_id": None, "case_id": None, "metadata": {"source_split": split}, "eligibility": "conditionally_eligible", "exclusion_reasons": ["LICENSE_UNKNOWN"]})
            if len(candidates) >= limit:
                return candidates
    return candidates


def _severstal_candidates(limit: int) -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "data" / "severstal"
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with (root / "train.csv").open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageId") or row.get("ImageId_ClassId", "").rsplit("_", 1)[0]
            class_id = row.get("ClassId") or row.get("ImageId_ClassId", "").rsplit("_", 1)[-1]
            encoded = row.get("EncodedPixels") or ""
            if image_id and encoded:
                grouped[image_id].append({"class_id": int(class_id), "encoding": "rle", "rle": encoded})
    result = []
    for image_id in sorted(grouped)[:limit]:
        image = root / "train_images" / image_id
        if not image.is_file():
            continue
        result.append({"source_entity_type": "external_dataset", "source_entity_id": f"severstal:{image_id}", "original_asset_id": f"severstal:{image_id}",
            "image_relative_path": image.resolve().relative_to(_asset_root()).as_posix(), "annotation_relative_path": "data/severstal/train.csv", "label_type": "mask_rle",
            "class_labels": sorted({str(x['class_id']) for x in grouped[image_id]}), "bbox_annotations": [], "mask_annotations": grouped[image_id], "whole_image_label": None,
            "quality_status": "legacy_only", "review_status": "source_annotation", "license_status": "license_unknown", "lineage_group": f"severstal:{image_id}",
            "duplicate_group": None, "batch_id": None, "case_id": None, "metadata": {"mask_dimensions": [256, 1600]}, "eligibility": "conditionally_eligible", "exclusion_reasons": ["LICENSE_UNKNOWN"]})
    return result


def _database_candidates(source: str, limit: int) -> list[dict[str, Any]]:
    with get_connection() as connection:
        if source == "ksdd2_reviewed":
            rows = connection.execute("SELECT * FROM patchcore_samples WHERE status='reviewed' AND whole_image_label IN ('good','anomaly') ORDER BY sample_id LIMIT ?", (limit,)).fetchall()
            result = []
            for row in rows:
                item = dict(row); path_value = str(item["image_url"] or "").lstrip("/")
                result.append({"source_entity_type": "patchcore_sample", "source_entity_id": item["sample_id"], "original_asset_id": item.get("image_id") or item["sample_id"],
                    "image_relative_path": path_value, "annotation_relative_path": None, "image_sha256": item["image_sha256"], "perceptual_hash": item["perceptual_hash"], "label_type": "whole_image",
                    "class_labels": [item["whole_image_label"]], "bbox_annotations": [], "mask_annotations": [], "whole_image_label": item["whole_image_label"], "quality_status": item["quality_status"],
                    "review_status": "human_confirmed", "license_status": _loads(item["license_json"], {}).get("status", "license_unknown"), "lineage_group": item.get("source_group") or item["sample_id"],
                    "duplicate_group": item["duplicate_group"], "batch_id": item["batch_id"], "case_id": item["source_case_id"], "metadata": {"intended_usage": item["intended_usage"]},
                    "eligibility": "conditionally_eligible", "exclusion_reasons": ["LICENSE_UNKNOWN"]})
            return result
        if source == "formal_cases":
            rows = connection.execute("SELECT case_id,source_image_ref,material_type,process_type,batch_id,final_class_summary_json,quality_summary_json,training_relevance FROM cases WHERE status='published' ORDER BY case_id LIMIT ?", (limit,)).fetchall()
            return [_case_candidate(dict(item)) for item in rows]
        if source == "review_conclusions":
            rows = connection.execute("SELECT r.review_id,r.record_id,r.final_label,r.conclusion_json,i.image_url FROM review_tasks r JOIN inference_records i ON i.record_id=r.record_id WHERE r.status='completed' ORDER BY r.review_id LIMIT ?", (limit,)).fetchall()
            return [_review_candidate(dict(item)) for item in rows]
    return []


def _case_candidate(item: dict[str, Any]) -> dict[str, Any]:
    relative = str(item.get("source_image_ref") or "").lstrip("/")
    labels = _loads(item.get("final_class_summary_json"), {})
    return {"source_entity_type": "formal_case", "source_entity_id": item["case_id"], "original_asset_id": item["case_id"], "image_relative_path": relative,
        "annotation_relative_path": None, "label_type": "class_labels", "class_labels": list(labels) if isinstance(labels, dict) else [], "bbox_annotations": [], "mask_annotations": [],
        "whole_image_label": None, "quality_status": _loads(item.get("quality_summary_json"), {}).get("status", "unavailable"), "review_status": "human_confirmed",
        "license_status": "internal_authorized", "lineage_group": item["case_id"], "duplicate_group": None, "batch_id": item.get("batch_id"), "case_id": item["case_id"],
        "material_type": item.get("material_type"), "process_type": item.get("process_type"), "metadata": {}, "eligibility": item.get("training_relevance", "unknown"), "exclusion_reasons": []}


def _review_candidate(item: dict[str, Any]) -> dict[str, Any]:
    label = item.get("final_label")
    return {"source_entity_type": "review_task", "source_entity_id": item["review_id"], "original_asset_id": item["record_id"], "image_relative_path": str(item.get("image_url") or "").lstrip("/"),
        "annotation_relative_path": None, "label_type": "whole_image", "class_labels": [label] if label else [], "bbox_annotations": [], "mask_annotations": [], "whole_image_label": label,
        "quality_status": "unavailable", "review_status": "human_confirmed", "license_status": "internal_authorized", "lineage_group": item["record_id"], "duplicate_group": None,
        "batch_id": None, "case_id": None, "metadata": {}, "eligibility": "conditionally_eligible", "exclusion_reasons": ["TASK_LABEL_REVIEW_REQUIRED"]}


def _controlled_manifest_candidates(name: str, limit: int) -> list[dict[str, Any]]:
    safe_name = _safe_relative(name, field="manifest name")
    root = _controlled_import_root()
    path = (root / safe_name).resolve()
    if path.parent != root or path.suffix.lower() != ".json" or not path.is_file():
        raise ValidationError("controlled manifest is not registered")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValidationError("controlled manifest must contain an items array")
    return [dict(item) for item in items[:limit] if isinstance(item, dict)]


def load_candidates(source: str, *, limit: int, manifest_name: str | None = None) -> list[dict[str, Any]]:
    if source == "gc10": return _gc10_candidates(limit)
    if source == "severstal": return _severstal_candidates(limit)
    if source in {"ksdd2_reviewed", "formal_cases", "review_conclusions"}: return _database_candidates(source, limit)
    if source == "controlled_manifest" and manifest_name: return _controlled_manifest_candidates(manifest_name, limit)
    raise ValidationError("unsupported controlled source")


def _normalize_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    source_type = str(candidate.get("source_entity_type") or "")
    if source_type not in SOURCE_TYPES:
        raise ValidationError("invalid source_entity_type")
    image_relative = _safe_relative(str(candidate.get("image_relative_path") or ""), field="image path")
    lowered = set(PurePosixPath(image_relative.lower()).stem.replace("-", "_").split("_"))
    exclusion = list(candidate.get("exclusion_reasons") or [])
    if lowered & DERIVED_ASSET_MARKERS:
        exclusion.append("DERIVED_ASSET_NOT_ORIGINAL")
    image = _resolve_asset(image_relative)
    if not image.is_file():
        raise ValidationError(f"source image is missing: {image_relative}")
    annotation_relative = candidate.get("annotation_relative_path")
    annotation = _resolve_asset(_safe_relative(str(annotation_relative), field="annotation path")) if annotation_relative else None
    if annotation and not annotation.is_file():
        raise ValidationError("source annotation is missing")
    image_sha = _sha256_file(image)
    supplied_sha = candidate.get("image_sha256")
    if supplied_sha and supplied_sha != image_sha:
        raise ValidationError("source image SHA-256 does not match candidate")
    license_status = str(candidate.get("license_status") or "license_unknown")
    eligibility = str(candidate.get("eligibility") or "unknown")
    if license_status not in PRODUCTION_LICENSES and eligibility == "eligible":
        eligibility = "conditionally_eligible"; exclusion.append("LICENSE_NOT_PRODUCTION_VERIFIED")
    if "DERIVED_ASSET_NOT_ORIGINAL" in exclusion:
        eligibility = "not_eligible"
    return {**candidate, "image_relative_path": image_relative, "image_sha256": image_sha, "perceptual_hash": candidate.get("perceptual_hash") or _average_hash(image),
        "annotation_relative_path": _safe_relative(str(annotation_relative), field="annotation path") if annotation_relative else None,
        "annotation_sha256": _sha256_file(annotation) if annotation else None, "license_status": license_status, "eligibility": eligibility,
        "exclusion_reasons": sorted(set(exclusion)), "lineage_group": str(candidate.get("lineage_group") or candidate.get("original_asset_id") or candidate["source_entity_id"]),
        "metadata": dict(candidate.get("metadata") or {})}


def import_preview(dataset_id: str, source: str, *, limit: int, manifest_name: str | None = None) -> dict[str, Any]:
    dataset = get_dataset_v1(dataset_id)
    if dataset["status"] == "archived": raise ConflictError("archived dataset is read-only")
    candidates = load_candidates(source, limit=limit, manifest_name=manifest_name)
    normalized, conflicts = [], []
    for index, candidate in enumerate(candidates):
        try: normalized.append(_normalize_candidate(candidate))
        except DatasetCenterError as exc: conflicts.append({"index": index, "reason": str(exc)})
    with get_connection() as connection:
        existing_sources = {(row[0], row[1]) for row in connection.execute("SELECT source_entity_type,source_entity_id FROM dataset_items WHERE dataset_id=?", (dataset_id,))}
        existing_hashes = {row[0] for row in connection.execute("SELECT image_sha256 FROM dataset_items WHERE dataset_id=?", (dataset_id,))}
    duplicate_sources = sum((item["source_entity_type"], str(item["source_entity_id"])) in existing_sources for item in normalized)
    exact_duplicates = sum(item["image_sha256"] in existing_hashes for item in normalized)
    excluded = sum(item["eligibility"] == "not_eligible" for item in normalized)
    material=[{"source_entity_type":item["source_entity_type"],"source_entity_id":str(item["source_entity_id"]),"image_sha256":item["image_sha256"],"eligibility":item["eligibility"]} for item in normalized]
    digest=hashlib.sha256(_json({"dataset_id":dataset_id,"source":source,"limit":limit,"manifest_name":manifest_name,"items":material}).encode()).hexdigest()
    license_issues=sum(item["license_status"] not in PRODUCTION_LICENSES for item in normalized)
    label_issues=sum(not (item.get("class_labels") or item.get("whole_image_label")) for item in normalized)
    perceptual_duplicates=sum(bool(item.get("duplicate_group")) and item["image_sha256"] not in existing_hashes for item in normalized)
    representatives=[{"source_entity_type":item["source_entity_type"],"source_entity_id":str(item["source_entity_id"]),"labels":item.get("class_labels",[])[:8],
        "eligibility":item["eligibility"],"license_status":item["license_status"],"exclusion_reasons":item.get("exclusion_reasons",[])[:8]} for item in normalized[:20]]
    return {"source": source, "requested": len(candidates), "valid": len(normalized), "would_insert": len(normalized) - duplicate_sources,
        "duplicate_sources": duplicate_sources, "exact_duplicates": exact_duplicates,"perceptual_duplicates":perceptual_duplicates,"excluded": excluded,
        "license_issues":license_issues,"label_issues":label_issues,"conflicts": conflicts,"representatives":representatives,"preview_digest":digest,"candidates": normalized}


def import_apply(dataset_id: str, source: str, *, limit: int, actor: str, manifest_name: str | None = None, preview_digest: str | None = None) -> dict[str, Any]:
    preview = import_preview(dataset_id, source, limit=limit, manifest_name=manifest_name)
    if preview_digest and preview_digest != preview["preview_digest"]: raise ConflictError("import preview is stale; run preview again")
    timestamp, inserted = _now(), 0
    with get_connection() as connection:
        for item in preview["candidates"]:
            duplicate = connection.execute("SELECT item_id FROM dataset_items WHERE dataset_id=? AND source_entity_type=? AND source_entity_id=?", (dataset_id, item["source_entity_type"], str(item["source_entity_id"]))).fetchone()
            if duplicate: continue
            duplicate_group = item.get("duplicate_group")
            exact = connection.execute("SELECT duplicate_group,item_id FROM dataset_items WHERE dataset_id=? AND image_sha256=? LIMIT 1", (dataset_id, item["image_sha256"])).fetchone()
            if exact:
                duplicate_group = exact["duplicate_group"] or f"DUP_SHA_{item['image_sha256'][:16]}"
                connection.execute("UPDATE dataset_items SET duplicate_group=? WHERE item_id=? AND duplicate_group IS NULL", (duplicate_group, exact["item_id"]))
            elif item.get("perceptual_hash"):
                near_rows = [near for near in connection.execute("SELECT item_id,perceptual_hash,duplicate_group FROM dataset_items WHERE dataset_id=? AND perceptual_hash IS NOT NULL", (dataset_id,)).fetchall()
                             if _hash_distance(item["perceptual_hash"], near["perceptual_hash"]) <= 5]
                if near_rows:
                    existing_groups = sorted({str(near["duplicate_group"]) for near in near_rows if near["duplicate_group"]})
                    duplicate_group = existing_groups[0] if existing_groups else f"DUP_PHASH_{min(str(near['item_id']) for near in near_rows)}"
                    for old_group in existing_groups[1:]:
                        connection.execute("UPDATE dataset_items SET duplicate_group=? WHERE dataset_id=? AND duplicate_group=?", (duplicate_group, dataset_id, old_group))
                    connection.executemany("UPDATE dataset_items SET duplicate_group=? WHERE item_id=?", [(duplicate_group, near["item_id"]) for near in near_rows])
            connection.execute("""INSERT INTO dataset_items(item_id,dataset_id,source_entity_type,source_entity_id,original_asset_id,image_relative_path,image_sha256,perceptual_hash,
                annotation_relative_path,annotation_sha256,label_type,class_labels_json,bbox_annotations_json,mask_annotations_json,whole_image_label,quality_status,review_status,license_status,
                lineage_group,duplicate_group,batch_id,case_id,material_type,process_type,camera_id,capture_time,eligibility,exclusion_reasons_json,metadata_json,created_at,updated_at,row_version)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)""",
                (_id("DSI"), dataset_id, item["source_entity_type"], str(item["source_entity_id"]), str(item.get("original_asset_id") or item["source_entity_id"]), item["image_relative_path"], item["image_sha256"], item.get("perceptual_hash"),
                 item.get("annotation_relative_path"), item.get("annotation_sha256"), item.get("label_type", "unknown"), _json(item.get("class_labels", [])), _json(item.get("bbox_annotations", [])), _json(item.get("mask_annotations", [])),
                 item.get("whole_image_label"), item.get("quality_status", "unavailable"), item.get("review_status", "unknown"), item["license_status"], item["lineage_group"], duplicate_group,
                 item.get("batch_id"), item.get("case_id"), item.get("material_type"), item.get("process_type"), item.get("camera_id"), item.get("capture_time"), item["eligibility"],
                 _json(item.get("exclusion_reasons", [])), _json(item.get("metadata", {})), timestamp, timestamp))
            inserted += 1
        connection.execute("UPDATE datasets SET image_count=(SELECT COUNT(*) FROM dataset_items WHERE dataset_id=?),updated_at=?,row_version=row_version+1 WHERE id=?", (dataset_id, timestamp, dataset_id))
        _event(connection, dataset_id, "ITEMS_IMPORT_PREVIEWED", actor, {"source": source, "valid": preview["valid"], "would_insert": preview["would_insert"]})
        _event(connection, dataset_id, "ITEMS_IMPORTED", actor, {"source": source, "inserted": inserted, "duplicates": preview["duplicate_sources"], "conflicts": len(preview["conflicts"])})
    return {key: value for key, value in preview.items() if key != "candidates"} | {"inserted": inserted}


def create_version(dataset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    dataset = get_dataset_v1(dataset_id)
    if dataset["status"] == "archived": raise ConflictError("archived dataset is read-only")
    if payload["purpose"] == "production_candidate" and dataset["license_status"] not in PRODUCTION_LICENSES:
        raise ValidationError("production_candidate requires a verified dataset license")
    parent = payload.get("parent_version_id")
    if parent:
        with get_connection() as connection:
            parent_row = connection.execute("SELECT dataset_id FROM dataset_versions WHERE dataset_version_id=?", (parent,)).fetchone()
        if not parent_row or parent_row["dataset_id"] != dataset_id: raise ValidationError("parent version must belong to the same dataset")
    version_id, timestamp = _id("DSV"), _now()
    try:
        with get_connection() as connection:
            connection.execute("""INSERT INTO dataset_versions(dataset_version_id,dataset_id,version,task_type,purpose,status,parent_version_id,taxonomy_version,
                preprocessing_config_json,augmentation_policy_json,provisional,created_at,row_version,extensions_json) VALUES(?,?,?,?,?,'building',?,?,?,?,?,?,1,?)""",
                (version_id, dataset_id, payload["version"], dataset["task_type"], payload["purpose"], parent, dataset["defect_taxonomy_version"], _json(payload.get("preprocessing_config", {})),
                 _json(payload.get("augmentation_policy", {})), 1 if payload.get("provisional", True) else 0, timestamp, _json(payload.get("extensions", {}))))
            _event(connection, dataset_id, "VERSION_CREATED", payload.get("actor", "admin"), {"version": payload["version"], "purpose": payload["purpose"]}, version_id)
    except sqlite3.IntegrityError as exc: raise ConflictError("dataset version already exists") from exc
    return get_version(version_id)


def list_versions(dataset_id: str) -> list[dict[str, Any]]:
    get_dataset_v1(dataset_id)
    with get_connection() as connection: rows = connection.execute("SELECT * FROM dataset_versions WHERE dataset_id=? ORDER BY created_at DESC", (dataset_id,)).fetchall()
    return [_row(item) for item in rows]  # type: ignore[misc]


def get_version(version_id: str) -> dict[str, Any]:
    with get_connection() as connection: result = _row(connection.execute("SELECT * FROM dataset_versions WHERE dataset_version_id=?", (version_id,)).fetchone())
    if not result: raise NotFoundError("dataset version not found")
    return result


def _group_key(item: dict[str, Any], isolate_batch: bool) -> str:
    for field in ("duplicate_group", "lineage_group", "case_id"):
        if item.get(field): return f"{field}:{item[field]}"
    if isolate_batch and item.get("batch_id"): return f"batch_id:{item['batch_id']}"
    return f"source:{item['source_entity_type']}:{item['source_entity_id']}"


def _connected_groups(items: list[dict[str, Any]], isolate_batch: bool) -> dict[str, list[dict[str, Any]]]:
    """Build union components so every enabled grouping constraint is honored."""
    parent = {item["item_id"]: item["item_id"] for item in items}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    fields = ["duplicate_group", "lineage_group", "case_id"] + (["batch_id"] if isolate_batch else [])
    for field in fields:
        seen: dict[str, str] = {}
        for item in items:
            value = item.get(field)
            if not value:
                continue
            key = str(value)
            if key in seen: union(item["item_id"], seen[key])
            else: seen[key] = item["item_id"]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[find(item["item_id"])].append(item)
    return groups


def _primary_label(item: dict[str, Any]) -> str:
    if item.get("whole_image_label"): return str(item["whole_image_label"])
    labels = item.get("class_labels") or []
    return str(sorted(labels)[0]) if labels else "__unlabeled__"


def split_version(version_id: str, ratios: dict[str, float], seed: int, algorithm_version: str, isolate_batch: bool, stratify_by: str, expected_row_version: int, actor: str) -> dict[str, Any]:
    version = get_version(version_id)
    if version["status"] != "building": raise ConflictError("only a building version can be split")
    if version["row_version"] != expected_row_version: raise ConflictError("dataset version row_version conflict")
    dataset_id, purpose = version["dataset_id"], version["purpose"]
    items = list_items(dataset_id, limit=1000_000)
    eligible = [item for item in items if item["eligibility"] == "eligible" or (purpose == "experiment" and item["eligibility"] == "conditionally_eligible")]
    if not eligible: raise ValidationError("no eligible items are available for this version")
    groups = _connected_groups(eligible, isolate_batch)
    targets = {name: len(eligible) * ratio for name, ratio in ratios.items()}
    counts = Counter(); assignments: dict[str, str] = {}
    ordered = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{algorithm_version}:{key}".encode()).hexdigest())
    for key in ordered:
        allowed = list(ratios)
        if version["task_type"] == "anomaly_detection" and any(item.get("whole_image_label") == "anomaly" for item in groups[key]):
            allowed = [name for name in allowed if name != "train"]
            if not allowed:
                raise ValidationError("PatchCore anomaly samples require a non-training split")
        requested = {str(item.get("metadata", {}).get("requested_split")) for item in groups[key] if item.get("metadata", {}).get("requested_split")}
        if len(requested) == 1 and next(iter(requested)) in allowed:
            allowed = [next(iter(requested))]
        candidates = sorted(allowed, key=lambda name: ((counts[name] + len(groups[key])) / max(targets[name], 0.0001), name))
        chosen = candidates[0]
        for item in groups[key]: assignments[item["item_id"]] = chosen
        counts[chosen] += len(groups[key])
    warnings: list[dict[str, Any]] = []
    if stratify_by == "primary_label":
        label_groups = Counter(_primary_label(item) for item in eligible)
        for label, count in label_groups.items():
            if count < len([ratio for ratio in ratios.values() if ratio > 0]): warnings.append({"code": "SMALL_CLASS_IMPERFECT_SPLIT", "label": label, "count": count})
    timestamp = _now()
    with get_connection() as connection:
        current = connection.execute("SELECT row_version,status FROM dataset_versions WHERE dataset_version_id=?", (version_id,)).fetchone()
        if not current or current["row_version"] != expected_row_version or current["status"] != "building": raise ConflictError("dataset version changed while splitting")
        connection.execute("DELETE FROM dataset_splits WHERE dataset_version_id=?", (version_id,))
        connection.execute("DELETE FROM dataset_version_items WHERE dataset_version_id=?", (version_id,))
        for item in eligible:
            connection.execute("""INSERT INTO dataset_version_items(dataset_version_id,item_id,split,frozen_image_sha256,frozen_annotation_sha256,frozen_label_snapshot_json,
                frozen_metadata_snapshot_json,source_reference_snapshot_json,lineage_group,duplicate_group,inclusion_reason,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (version_id, item["item_id"], assignments[item["item_id"]], item["image_sha256"], item.get("annotation_sha256"), _json(_label_snapshot(item)), _json(_metadata_snapshot(item)),
                 _json(_source_snapshot(item)), item["lineage_group"], item.get("duplicate_group"), "eligible_at_split" if item["eligibility"] == "eligible" else "experimental_conditional_license", timestamp))
        for name, ratio in sorted(ratios.items()):
            actual = counts[name] / len(eligible)
            connection.execute("INSERT INTO dataset_splits(split_id,dataset_version_id,name,item_count,target_ratio,actual_ratio,deviation,policy_json,warnings_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (_id("DSS"), version_id, name, counts[name], ratio, actual, actual-ratio, _json({"group_priority": ["duplicate_group","lineage_group","case_id"] + (["batch_id"] if isolate_batch else []) + ["source"], "stratify_by": stratify_by}), _json(warnings), timestamp))
        connection.execute("UPDATE dataset_versions SET item_count=?,split_summary_json=?,split_seed=?,split_algorithm_version=?,validation_result_json=?,row_version=row_version+1 WHERE dataset_version_id=?",
            (len(eligible), _json(dict(counts)), seed, algorithm_version, _json({"warnings": warnings, "hard_conflicts": []}), version_id))
        _event(connection, dataset_id, "VERSION_SPLIT_CREATED", actor, {"counts": dict(counts), "warnings": len(warnings), "algorithm_version": algorithm_version}, version_id)
    return get_version(version_id)


def _label_snapshot(item: dict[str, Any]) -> dict[str, Any]:
    return {"label_type": item["label_type"], "class_labels": item.get("class_labels", []), "bbox_annotations": item.get("bbox_annotations", []), "mask_annotations": item.get("mask_annotations", []), "whole_image_label": item.get("whole_image_label")}


def _metadata_snapshot(item: dict[str, Any]) -> dict[str, Any]:
    return {"image_relative_path": item["image_relative_path"], "annotation_relative_path": item.get("annotation_relative_path"), "quality_status": item["quality_status"],
        "review_status": item["review_status"], "license_status": item["license_status"], "batch_id": item.get("batch_id"), "case_id": item.get("case_id"),
        "material_type": item.get("material_type"), "process_type": item.get("process_type"), "camera_id": item.get("camera_id"), "metadata": item.get("metadata", {})}


def _source_snapshot(item: dict[str, Any]) -> dict[str, Any]:
    return {"source_entity_type": item["source_entity_type"], "source_entity_id": item["source_entity_id"], "original_asset_id": item["original_asset_id"]}


def _validate_task_item(task: str, item: dict[str, Any], split: str) -> list[str]:
    errors = []
    if task == "classification" and not (item.get("whole_image_label") or item.get("class_labels")): errors.append("CLASSIFICATION_LABEL_MISSING")
    if task == "detection":
        if item.get("label_type") != "bbox" or not item.get("bbox_annotations"):
            errors.append("DETECTION_BBOX_MISSING")
        for box in item.get("bbox_annotations", []):
            coordinates = box.get("coordinates") if isinstance(box, dict) else None
            if box.get("format") != "yolo_cxcywh_normalized" or not isinstance(coordinates, list) or len(coordinates) != 4 or any(not isinstance(value, (int, float)) or value < 0 or value > 1 for value in coordinates) or (coordinates and (coordinates[2] <= 0 or coordinates[3] <= 0)):
                errors.append("DETECTION_BBOX_INVALID")
    if task == "segmentation":
        masks = item.get("mask_annotations") or []
        if not masks:
            errors.append("SEGMENTATION_MASK_MISSING")
        else:
            try:
                with Image.open(_resolve_asset(item["image_relative_path"])) as source_image:
                    image_size = source_image.size
                for mask in masks:
                    if mask.get("mask_relative_path"):
                        with Image.open(_resolve_asset(mask["mask_relative_path"])) as mask_image:
                            if mask_image.size != image_size: errors.append("SEGMENTATION_MASK_SIZE_MISMATCH")
                    elif mask.get("encoding") == "rle":
                        dimensions = item.get("metadata", {}).get("mask_dimensions")
                        if dimensions and tuple(reversed(dimensions)) != image_size and tuple(dimensions) != image_size:
                            errors.append("SEGMENTATION_MASK_SIZE_MISMATCH")
                    else:
                        errors.append("SEGMENTATION_MASK_FORMAT_INVALID")
            except (DatasetCenterError, OSError):
                errors.append("SEGMENTATION_MASK_UNREADABLE")
    if task == "anomaly_detection":
        if item.get("whole_image_label") not in {"good", "anomaly"}: errors.append("ANOMALY_LABEL_INVALID")
        if split == "train" and item.get("whole_image_label") != "good": errors.append("PATCHCORE_ANOMALY_IN_TRAIN")
        if split == "train" and item.get("review_status") not in {"human_confirmed", "completed"}: errors.append("PATCHCORE_TRAIN_GOOD_NOT_HUMAN_REVIEWED")
    return errors


def _contains_test_augmentation_source(value: Any, key: str = "") -> bool:
    if isinstance(value, dict):
        return any(_contains_test_augmentation_source(child, str(child_key)) for child_key, child in value.items())
    if isinstance(value, list):
        return any(_contains_test_augmentation_source(child, key) for child in value)
    return "source" in key.lower() and str(value).lower() in {"test", "test_split"}


def _version_rows(connection: sqlite3.Connection, version_id: str) -> list[dict[str, Any]]:
    rows = connection.execute("""SELECT vi.*,i.* FROM dataset_version_items vi JOIN dataset_items i ON i.item_id=vi.item_id
        WHERE vi.dataset_version_id=? ORDER BY vi.split,vi.item_id""", (version_id,)).fetchall()
    return [_row(item) for item in rows]  # type: ignore[misc]


def _leakage_findings(rows: list[dict[str, Any]], isolate_batch: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hard, warnings = [], []
    for field, code in (("image_sha256","SHA_CROSS_SPLIT"),("perceptual_hash","PERCEPTUAL_DUPLICATE_CROSS_SPLIT"),("lineage_group","LINEAGE_CROSS_SPLIT"),("case_id","CASE_CROSS_SPLIT"),("annotation_sha256","ANNOTATION_REUSED_CROSS_SPLIT")):
        groups: dict[str, set[str]] = defaultdict(set)
        for item in rows:
            if item.get(field): groups[str(item[field])].add(item["split"])
        for value, splits in groups.items():
            if len(splits) > 1: hard.append({"code": code, "value_prefix": value[:16], "splits": sorted(splits)})
    if isolate_batch:
        groups = defaultdict(set)
        for item in rows:
            if item.get("batch_id"): groups[str(item["batch_id"])].add(item["split"])
        for value, splits in groups.items():
            if len(splits) > 1: hard.append({"code": "BATCH_CROSS_SPLIT", "value": value, "splits": sorted(splits)})
    calibration_sources = {item["source_entity_id"] for item in rows if item["split"] == "threshold_calibration"}
    test_sources = {item["source_entity_id"] for item in rows if item["split"] == "test"}
    if calibration_sources & test_sources: hard.append({"code": "CALIBRATION_TEST_SOURCE_OVERLAP", "count": len(calibration_sources & test_sources)})
    return hard, warnings


def validate_version(version_id: str, expected_row_version: int, actor: str, production_warning_policy: str = "reject") -> dict[str, Any]:
    version = get_version(version_id)
    if version["status"] != "building": raise ConflictError("only a building version can enter validation")
    if version["row_version"] != expected_row_version: raise ConflictError("dataset version row_version conflict")
    with get_connection() as connection: rows = _version_rows(connection, version_id)
    if not rows: raise ValidationError("split must be created before validation")
    hard: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = list(version.get("validation_result", {}).get("warnings", []))
    for item in rows:
        for code in _validate_task_item(version["task_type"], item, item["split"]): hard.append({"code": code, "item_id": item["item_id"]})
        taxonomy_classes = set(version.get("extensions", {}).get("taxonomy_classes", []))
        if taxonomy_classes and any(label not in taxonomy_classes for label in item.get("class_labels", [])):
            hard.append({"code": "LABEL_OUTSIDE_TAXONOMY", "item_id": item["item_id"]})
        if item["quality_status"] in BLOCKED_QUALITY: hard.append({"code": "QUALITY_TECHNICAL_BLOCK", "item_id": item["item_id"]})
        if version["purpose"] == "production_candidate" and item["license_status"] not in PRODUCTION_LICENSES: hard.append({"code": "LICENSE_NOT_PRODUCTION_VERIFIED", "item_id": item["item_id"]})
        if version["purpose"] == "production_candidate" and production_warning_policy == "reject" and item["quality_status"] == "warning": hard.append({"code": "QUALITY_WARNING_PRODUCTION_REJECTED", "item_id": item["item_id"]})
    if _contains_test_augmentation_source(version.get("augmentation_policy", {})):
        hard.append({"code": "TEST_USED_AS_AUGMENTATION_SOURCE"})
    leakage, leak_warnings = _leakage_findings(rows, isolate_batch=any("batch_id" in split.get("policy", {}).get("group_priority", []) for split in _get_splits(version_id)))
    hard.extend(leakage); warnings.extend(leak_warnings)
    result = {"valid": not hard, "hard_conflicts": hard, "warnings": warnings, "checked_at": _now(), "item_count": len(rows)}
    new_status = "validating" if not hard else "invalid"
    with get_connection() as connection:
        current = connection.execute("SELECT row_version,status FROM dataset_versions WHERE dataset_version_id=?", (version_id,)).fetchone()
        if not current or current["row_version"] != expected_row_version or current["status"] != "building": raise ConflictError("dataset version changed during validation")
        _event(connection, version["dataset_id"], "VERSION_VALIDATION_STARTED", actor, {"item_count": len(rows)}, version_id)
        connection.execute("UPDATE dataset_versions SET status=?,validation_result_json=?,row_version=row_version+1 WHERE dataset_version_id=?", (new_status, _json(result), version_id))
        _event(connection, version["dataset_id"], "VERSION_VALIDATED", actor, {"valid": not hard, "hard_conflicts": len(hard), "warnings": len(warnings)}, version_id)
    return get_version(version_id)


def _get_splits(version_id: str) -> list[dict[str, Any]]:
    with get_connection() as connection: rows = connection.execute("SELECT * FROM dataset_splits WHERE dataset_version_id=? ORDER BY name", (version_id,)).fetchall()
    return [_row(item) for item in rows]  # type: ignore[misc]


def _manifest_payload(version: dict[str, Any], rows: list[dict[str, Any]], splits: list[dict[str, Any]]) -> dict[str, Any]:
    items = []
    for item in sorted(rows, key=lambda value: (value["split"], value["item_id"])):
        metadata = _loads(item["frozen_metadata_snapshot_json"], {}) if "frozen_metadata_snapshot_json" in item else item.get("frozen_metadata_snapshot", {})
        items.append({"item_id": item["item_id"], "split": item["split"], "image_relative_path": metadata.get("image_relative_path"), "annotation_relative_path": metadata.get("annotation_relative_path"),
            "image_sha256": item["frozen_image_sha256"], "annotation_sha256": item.get("frozen_annotation_sha256"), "label": _loads(item["frozen_label_snapshot_json"], {}),
            "source_reference": _loads(item["source_reference_snapshot_json"], {}), "lineage_group": item["lineage_group"], "duplicate_group": item.get("duplicate_group"),
            "quality": metadata.get("quality_status"), "license": metadata.get("license_status"), "review_status": metadata.get("review_status")})
    return {"schema_version": "dataset-manifest-v1", "dataset_version_id": version["dataset_version_id"], "dataset_id": version["dataset_id"], "version": version["version"],
        "task_type": version["task_type"], "purpose": version["purpose"], "provisional": version["provisional"], "taxonomy": version["taxonomy_version"],
        "split_policy": [{"name": split["name"], "target_ratio": split["target_ratio"], "actual_ratio": split["actual_ratio"], "policy": split["policy"]} for split in splits],
        "seed": version["split_seed"], "algorithm_version": version["split_algorithm_version"], "config_snapshot": {"preprocessing": version["preprocessing_config"], "augmentation": version["augmentation_policy"]},
        "counts": {"items": len(items), "splits": dict(Counter(item["split"] for item in items))}, "generated_at": version["created_at"], "items": items}


def freeze_version(version_id: str, expected_row_version: int, actor: str) -> dict[str, Any]:
    version = get_version(version_id)
    if version["status"] != "validating" or not version.get("validation_result", {}).get("valid"): raise ConflictError("only a successfully validated version can be frozen")
    if version["row_version"] != expected_row_version: raise ConflictError("dataset version row_version conflict")
    with get_connection() as connection:
        rows = _version_rows(connection, version_id)
    for item in rows:
        image = _resolve_asset(item["image_relative_path"])
        if not image.is_file(): raise ValidationError(f"source image missing for {item['item_id']}")
        if _sha256_file(image) != item["image_sha256"]: raise ValidationError(f"source image SHA-256 changed for {item['item_id']}")
        if item.get("annotation_relative_path"):
            annotation = _resolve_asset(item["annotation_relative_path"])
            if not annotation.is_file() or _sha256_file(annotation) != item["annotation_sha256"]: raise ValidationError(f"source annotation changed for {item['item_id']}")
    splits = _get_splits(version_id)
    # Refresh complete snapshots immediately before canonical serialization.
    with get_connection() as connection:
        for item in rows:
            connection.execute("UPDATE dataset_version_items SET frozen_image_sha256=?,frozen_annotation_sha256=?,frozen_label_snapshot_json=?,frozen_metadata_snapshot_json=?,source_reference_snapshot_json=? WHERE dataset_version_id=? AND item_id=?",
                (item["image_sha256"], item.get("annotation_sha256"), _json(_label_snapshot(item)), _json(_metadata_snapshot(item)), _json(_source_snapshot(item)), version_id, item["item_id"]))
        raw_rows = [dict(row) for row in connection.execute("SELECT * FROM dataset_version_items WHERE dataset_version_id=? ORDER BY split,item_id", (version_id,)).fetchall()]
    payload = _manifest_payload(version, raw_rows, splits)
    serialized = _json(payload).encode("utf-8")
    digest = hashlib.sha256(serialized).hexdigest()
    root = _manifest_root(); relative = PurePosixPath(version["dataset_id"]) / f"{version_id}.json"
    target = root / Path(relative); target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(serialized)
    published = False
    try:
        with get_connection() as connection:
            current = connection.execute("SELECT row_version,status FROM dataset_versions WHERE dataset_version_id=?", (version_id,)).fetchone()
            if not current or current["row_version"] != expected_row_version or current["status"] != "validating": raise ConflictError("dataset version changed during freeze")
            _event(connection, version["dataset_id"], "VERSION_FREEZE_STARTED", actor, {"item_count": len(rows)}, version_id)
            os.replace(temporary, target); published = True
            timestamp = _now()
            class_distribution = Counter(label for item in rows for label in item.get("class_labels", []))
            source_summary = Counter(item["source_entity_type"] for item in rows); quality_summary = Counter(item["quality_status"] for item in rows); license_summary = Counter(item["license_status"] for item in rows)
            connection.execute("""UPDATE dataset_versions SET status='frozen',manifest_relative_path=?,manifest_sha256=?,item_count=?,class_distribution_json=?,split_summary_json=?,
                source_summary_json=?,quality_summary_json=?,license_summary_json=?,frozen_at=?,frozen_by=?,row_version=row_version+1 WHERE dataset_version_id=?""",
                (relative.as_posix(), digest, len(rows), _json(dict(class_distribution)), _json(dict(Counter(item["split"] for item in rows))), _json(dict(source_summary)), _json(dict(quality_summary)), _json(dict(license_summary)), timestamp, actor, version_id))
            connection.execute("UPDATE datasets SET latest_version_id=?,status='active',updated_at=?,row_version=row_version+1 WHERE id=?", (version_id, timestamp, version["dataset_id"]))
            _event(connection, version["dataset_id"], "VERSION_FROZEN", actor, {"manifest_sha256": digest, "item_count": len(rows)}, version_id)
    except Exception:
        temporary.unlink(missing_ok=True)
        if published: target.unlink(missing_ok=True)
        try:
            with get_connection() as connection:
                _event(connection, version["dataset_id"], "VERSION_FREEZE_FAILED", actor, {"error_type": "freeze_publish_or_commit_failed"}, version_id)
        except Exception:
            pass
        raise
    return get_version(version_id)


def read_manifest(version_id: str) -> tuple[bytes, str]:
    version = get_version(version_id)
    if version["status"] not in {"frozen", "archived"} or not version.get("manifest_relative_path"): raise ConflictError("manifest is not published")
    relative = _safe_relative(version["manifest_relative_path"], field="manifest path")
    target = (_manifest_root() / Path(relative)).resolve()
    try: target.relative_to(_manifest_root())
    except ValueError as exc: raise ValidationError("manifest path escapes controlled root") from exc
    if not target.is_file(): raise NotFoundError("manifest artifact is missing")
    payload = target.read_bytes()
    if hashlib.sha256(payload).hexdigest() != version["manifest_sha256"]: raise ConflictError("manifest SHA-256 mismatch")
    return payload, f"{version_id}.json"


def verify_frozen_manifest(version_id: str, *, verify_sources: bool = True) -> dict[str, Any]:
    payload, _ = read_manifest(version_id); version = get_version(version_id)
    result = {"manifest_sha256_valid": hashlib.sha256(payload).hexdigest() == version["manifest_sha256"], "source_mismatches": []}
    if verify_sources:
        manifest = json.loads(payload)
        for item in manifest["items"]:
            path = _resolve_asset(item["image_relative_path"])
            if not path.is_file() or _sha256_file(path) != item["image_sha256"]: result["source_mismatches"].append({"item_id": item["item_id"], "code": "SOURCE_IMAGE_SHA_MISMATCH"})
    result["valid"] = result["manifest_sha256_valid"] and not result["source_mismatches"]
    return result


def list_events(version_id: str) -> list[dict[str, Any]]:
    version = get_version(version_id)
    with get_connection() as connection: rows = connection.execute("SELECT * FROM dataset_events WHERE dataset_id=? AND dataset_version_id=? ORDER BY created_at,event_id", (version["dataset_id"], version_id)).fetchall()
    return [_row(item) for item in rows]  # type: ignore[misc]


def list_dataset_events(dataset_id: str, *, limit: int = 200, offset: int = 0) -> list[dict[str, Any]]:
    get_dataset_v1(dataset_id)
    with get_connection() as connection: rows=connection.execute("SELECT * FROM dataset_events WHERE dataset_id=? ORDER BY created_at DESC,event_id LIMIT ? OFFSET ?",(dataset_id,min(max(limit,1),500),max(offset,0))).fetchall()
    return [_row(item) for item in rows]  # type: ignore[misc]


def version_snapshot(version_id: str, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
    version=get_version(version_id)
    with get_connection() as connection:
        total=connection.execute("SELECT COUNT(*) FROM dataset_version_items WHERE dataset_version_id=?",(version_id,)).fetchone()[0]
        rows=connection.execute("""SELECT vi.item_id,vi.split,vi.frozen_image_sha256,vi.frozen_annotation_sha256,vi.frozen_label_snapshot_json,
            vi.frozen_metadata_snapshot_json,vi.source_reference_snapshot_json,vi.lineage_group,vi.duplicate_group
            FROM dataset_version_items vi WHERE vi.dataset_version_id=? ORDER BY vi.split,vi.item_id LIMIT ? OFFSET ?""",(version_id,min(max(limit,1),500),max(offset,0))).fetchall()
    items=[]
    for row in rows:
        value=dict(row);value["label"]=_loads(value.pop("frozen_label_snapshot_json"),{});value["metadata"]=_loads(value.pop("frozen_metadata_snapshot_json"),{});value["source_reference"]=_loads(value.pop("source_reference_snapshot_json"),{});items.append(value)
    return {"version_id":version_id,"status":version["status"],"items":items,"total":total,"limit":min(max(limit,1),500),"offset":max(offset,0),"splits":_get_splits(version_id)}


def manifest_summary(version_id: str, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
    payload,_=read_manifest(version_id);manifest=json.loads(payload);items=manifest.get("items",[])
    safe=[]
    for item in items[max(offset,0):max(offset,0)+min(max(limit,1),500)]:
        safe.append({key:item.get(key) for key in ("item_id","split","image_sha256","annotation_sha256","label","source_reference","lineage_group","duplicate_group","quality","license","review_status")})
    return {"schema_version":manifest.get("schema_version"),"dataset_version_id":version_id,"manifest_sha256":get_version(version_id).get("manifest_sha256"),
        "version":manifest.get("version"),"task_type":manifest.get("task_type"),"purpose":manifest.get("purpose"),"provisional":manifest.get("provisional"),"taxonomy":manifest.get("taxonomy"),
        "counts":manifest.get("counts",{}),"config_snapshot":manifest.get("config_snapshot",{}),"generated_at":manifest.get("generated_at"),"items":safe,"total":len(items),"limit":min(max(limit,1),500),"offset":max(offset,0)}


def frozen_items(version_id: str) -> list[dict[str, Any]]:
    version = get_version(version_id)
    if version["status"] not in {"frozen", "archived"}: raise ConflictError("version is not frozen")
    with get_connection() as connection: rows = connection.execute("SELECT * FROM dataset_version_items WHERE dataset_version_id=? ORDER BY split,item_id", (version_id,)).fetchall()
    return [_row(item) for item in rows]  # type: ignore[misc]


def archive_version(version_id: str, expected_row_version: int, actor: str) -> dict[str, Any]:
    version = get_version(version_id)
    if version["status"] not in {"frozen", "invalid"}:
        raise ConflictError("only frozen or invalid versions can be archived")
    with get_connection() as connection:
        cursor = connection.execute("UPDATE dataset_versions SET status='archived',row_version=row_version+1 WHERE dataset_version_id=? AND row_version=? AND status IN ('frozen','invalid')", (version_id, expected_row_version))
        if cursor.rowcount != 1:
            raise ConflictError("dataset version row_version conflict")
        _event(connection, version["dataset_id"], "VERSION_ARCHIVED", actor, {}, version_id)
    return get_version(version_id)
