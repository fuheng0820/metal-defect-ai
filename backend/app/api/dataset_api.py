"""Legacy-compatible dataset API plus Dataset Center V1 endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Response

from backend.app.schemas.dataset_center import ArchiveRequest, DatasetCreate, DatasetUpdate, ImportRequest, SplitRequest, VersionAction, VersionCreate
from backend.app.services import dataset_center_service as center
from backend.app.services import record_service
from backend.app.utils.response import success_response
from scripts.check_yolo_dataset import DEFAULT_DATASET_DIR, DEFAULT_REPORT_PATH, check_dataset


router = APIRouter(prefix="/api/datasets", tags=["datasets"])
version_router = APIRouter(prefix="/api/dataset-versions", tags=["dataset-versions"])


def _call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except center.DatasetCenterError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("")
def list_datasets() -> dict:
    """Stable legacy list response used by the existing frontend."""
    return success_response(record_service.list_datasets(), "Dataset list.")


@router.get("/yolo/status")
def yolo_dataset_status() -> dict:
    report = check_dataset(DEFAULT_DATASET_DIR, DEFAULT_REPORT_PATH)
    return success_response(report, "YOLO dataset status.")


@router.get("/v1")
def list_datasets_v1(status:str|None=None,task_type:str|None=None,license_status:str|None=None,source_type:str|None=None,search:str|None=None,
                     limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0),paged:bool=False) -> dict:
    return success_response(_call(center.list_datasets_v1,filters={"status":status,"task_type":task_type,"license_status":license_status,"source_type":source_type,"search":search},limit=limit,offset=offset,paged=paged), "Dataset Center V1 datasets.")


@router.post("/v1", status_code=201)
def create_dataset_v1(payload: DatasetCreate) -> dict:
    return success_response(_call(center.create_dataset, payload.model_dump()), "Dataset created.")


@router.post("")
def create_dataset(payload: dict) -> dict:
    """Stable legacy create endpoint; V1 callers must use /api/datasets/v1."""
    try:
        return success_response(record_service.create_dataset(payload), "Dataset created.")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{dataset_id}")
def get_dataset_v1(dataset_id: str) -> dict:
    return success_response(_call(center.get_dataset_v1, dataset_id), "Dataset detail.")


@router.patch("/{dataset_id}")
def update_dataset_v1(dataset_id: str, payload: DatasetUpdate) -> dict:
    return success_response(_call(center.update_dataset, dataset_id, payload.model_dump()), "Dataset updated.")


@router.post("/{dataset_id}/archive")
def archive_dataset_v1(dataset_id: str, payload: ArchiveRequest) -> dict:
    return success_response(_call(center.archive_dataset, dataset_id, payload.expected_row_version, payload.actor), "Dataset archived.")


@router.get("/{dataset_id}/items")
def list_dataset_items(dataset_id: str, limit: int = Query(200, ge=1, le=1000), offset: int = Query(0, ge=0),paged:bool=False,
                       eligibility:str|None=None,quality_status:str|None=None,review_status:str|None=None,license_status:str|None=None,
                       source_entity_type:str|None=None,label:str|None=None,group:str|None=None) -> dict:
    return success_response(_call(center.list_items, dataset_id, limit=limit, offset=offset,paged=paged,filters={"eligibility":eligibility,"quality_status":quality_status,"review_status":review_status,"license_status":license_status,"source_entity_type":source_entity_type,"label":label,"group":group}), "Dataset items.")


@router.post("/{dataset_id}/items/import-preview")
def preview_dataset_items(dataset_id: str, payload: ImportRequest) -> dict:
    data = _call(center.import_preview, dataset_id, payload.source, limit=payload.limit, manifest_name=payload.manifest_name)
    data.pop("candidates", None)
    return success_response(data, "Import preview; no data was written.")


@router.post("/{dataset_id}/items/import-apply")
def apply_dataset_items(dataset_id: str, payload: ImportRequest) -> dict:
    return success_response(_call(center.import_apply, dataset_id, payload.source, limit=payload.limit, actor=payload.actor, manifest_name=payload.manifest_name,preview_digest=payload.preview_digest), "Dataset items imported.")


@router.get("/{dataset_id}/events")
def list_dataset_events(dataset_id:str,limit:int=Query(200,ge=1,le=500),offset:int=Query(0,ge=0))->dict:
    return success_response(_call(center.list_dataset_events,dataset_id,limit=limit,offset=offset),"Dataset audit events.")


@router.post("/{dataset_id}/versions", status_code=201)
def create_dataset_version(dataset_id: str, payload: VersionCreate) -> dict:
    return success_response(_call(center.create_version, dataset_id, payload.model_dump()), "Dataset version created.")


@router.get("/{dataset_id}/versions")
def list_dataset_versions(dataset_id: str) -> dict:
    return success_response(_call(center.list_versions, dataset_id), "Dataset versions.")


@version_router.get("/{version_id}")
def get_dataset_version(version_id: str) -> dict:
    return success_response(_call(center.get_version, version_id), "Dataset version detail.")


@version_router.post("/{version_id}/split")
def split_dataset_version(version_id: str, payload: SplitRequest) -> dict:
    return success_response(_call(center.split_version, version_id, payload.ratios, payload.seed, payload.algorithm_version, payload.isolate_batch, payload.stratify_by, payload.expected_row_version, payload.actor), "Dataset split created.")


@version_router.post("/{version_id}/validate")
def validate_dataset_version(version_id: str, payload: VersionAction) -> dict:
    return success_response(_call(center.validate_version, version_id, payload.expected_row_version, payload.actor, payload.production_warning_policy), "Dataset version validated.")


@version_router.post("/{version_id}/freeze")
def freeze_dataset_version(version_id: str, payload: VersionAction) -> dict:
    return success_response(_call(center.freeze_version, version_id, payload.expected_row_version, payload.actor), "Dataset version frozen.")


@version_router.get("/{version_id}/manifest")
def download_dataset_manifest(version_id: str) -> Response:
    payload, filename = _call(center.read_manifest, version_id)
    return Response(payload, media_type="application/json; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@version_router.get("/{version_id}/snapshot")
def get_dataset_version_snapshot(version_id:str,limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0))->dict:
    return success_response(_call(center.version_snapshot,version_id,limit=limit,offset=offset),"Dataset version snapshot.")


@version_router.get("/{version_id}/manifest-summary")
def get_dataset_manifest_summary(version_id:str,limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0))->dict:
    return success_response(_call(center.manifest_summary,version_id,limit=limit,offset=offset),"Dataset manifest summary.")


@version_router.post("/{version_id}/manifest/verify")
def verify_dataset_manifest(version_id:str)->dict:
    return success_response(_call(center.verify_frozen_manifest,version_id),"Dataset manifest verified.")


@version_router.get("/{version_id}/events")
def list_dataset_version_events(version_id: str) -> dict:
    return success_response(_call(center.list_events, version_id), "Dataset version events.")


@version_router.post("/{version_id}/archive")
def archive_dataset_version(version_id: str, payload: ArchiveRequest) -> dict:
    return success_response(_call(center.archive_version, version_id, payload.expected_row_version, payload.actor), "Dataset version archived.")
