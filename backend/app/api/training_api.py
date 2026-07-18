"""Training Center V1 control API; execution remains isolated in worker processes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from backend.app.schemas.response import ApiResponse
from backend.app.schemas.training_center import JobAction, RunResumeAction, RunRetryAction, TrainingJobCreate, TrainingJobUpdate
from backend.app.services import training_center_service as service
from backend.app.training import control_plane
from backend.app.training import artifacts as artifact_service
from backend.app.training import checkpoints as checkpoint_service
from backend.app.training.run_logs import TrainingLogError, read_logs
from backend.app.utils.paths import PROJECT_ROOT
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/training", tags=["training-center"])


def _error(exc: service.TrainingCenterError) -> JSONResponse:
    data = {"error_code": exc.code, **exc.details}
    return error_response(str(exc), data, exc.status_code)


@router.post("/jobs", response_model=ApiResponse, status_code=201)
def create_training_job(payload: TrainingJobCreate) -> Any:
    try: return success_response(service.create_job(payload.model_dump()), "Training draft created; no run was created.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.get("/jobs", response_model=ApiResponse)
def list_training_jobs(status: str | None = None, task_type: str | None = None, model_family: str | None = None,
                       dataset_version_id: str | None = None, purpose: str | None = None, priority: str | None = None,
                       requested_by: str | None = None, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), paged: bool = False) -> Any:
    filters = {"status": status, "task_type": task_type, "model_family": model_family, "dataset_version_id": dataset_version_id,
               "purpose": purpose, "priority": priority, "requested_by": requested_by}
    return success_response(service.list_jobs(filters, limit, offset, paged), "Training jobs.")


@router.get("/datasets/eligible", response_model=ApiResponse)
def list_trainable_dataset_versions(limit: int = Query(200, ge=1, le=500), offset: int = Query(0, ge=0)) -> Any:
    return success_response(service.list_trainable_dataset_versions(limit, offset), "Frozen DatasetVersions eligible for training selection.")


@router.get("/adapters", response_model=ApiResponse)
def list_training_adapters() -> Any:
    capability = control_plane.probe_capabilities()
    items = []
    for adapter in capability.get("adapters", []):
        item = dict(adapter)
        checkpoint = checkpoint_service.CAPABILITIES.get(item.get("adapter_id"), {})
        item.update(checkpoint)
        item["supports_retry"] = True
        item["adapter_version"] = item.get("adapter_id")
        items.append(item)
    return success_response({"items": items, "system": {key: capability.get(key) for key in ("cuda_available","cuda_version","gpu_name","gpu_memory_mb","cpu_logical_cores","available_memory_mb","disk_available_mb")}}, "Fixed training adapter capabilities.")


@router.get("/queue/summary", response_model=ApiResponse)
def training_queue_summary() -> Any:
    return success_response(service.queue_summary(), "SQLite queue and isolated Worker summary.")


@router.get("/workers", response_model=ApiResponse)
def list_training_workers() -> Any:
    return success_response(control_plane.list_workers(), "Read-only training workers.")


@router.get("/workers/{worker_id}", response_model=ApiResponse)
def get_training_worker(worker_id: str) -> Any:
    try: return success_response(control_plane.get_worker(worker_id), "Read-only training worker detail.")
    except control_plane.ControlPlaneError as exc: return error_response(str(exc), {"error_code": exc.code}, 404)


@router.get("/resources/summary", response_model=ApiResponse)
def training_resource_summary() -> Any:
    return success_response(control_plane.resource_summary(), "Read-only local training resource summary.")


@router.get("/runs", response_model=ApiResponse)
def list_training_runs(status: str | None = None, job_id: str | None = None, dataset_version_id: str | None = None,
                       limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), paged: bool = False) -> Any:
    return success_response(service.list_runs({"status": status, "job_id": job_id, "dataset_version_id": dataset_version_id}, limit, offset, paged), "Training runs.")


@router.get("/runs/{run_id}", response_model=ApiResponse)
def get_training_run(run_id: str) -> Any:
    try: return success_response(service.get_run(run_id), "Training run detail.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.get("/runs/{run_id}/events", response_model=ApiResponse)
def get_training_run_events(run_id: str, after_sequence: int | None = Query(None, ge=0), level: str | None = None,
                            limit: int = Query(500, ge=1, le=1000), offset: int = Query(0, ge=0)) -> Any:
    try: return success_response(service.list_events(run_id=run_id, limit=limit, offset=offset, after_sequence=after_sequence, level=level), "Training run events.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.get("/runs/{run_id}/artifacts", response_model=ApiResponse)
def get_training_run_artifacts(run_id: str,limit:int=Query(500,ge=1,le=1000),offset:int=Query(0,ge=0)) -> Any:
    try: service.get_run(run_id)
    except service.TrainingCenterError as exc: return _error(exc)
    return success_response(artifact_service.list_artifacts(run_id,limit,offset), "Read-only training artifacts.")


def _logs_root(run_id: str):
    run=service.get_run(run_id); relative=run.get("output_relative_path")
    if not relative: raise service.TrainingCenterError("TRAINING_LOG_NOT_FOUND","training logs are unavailable",404)
    value=__import__("pathlib").Path(relative)
    if value.is_absolute() or ".." in value.parts: raise service.TrainingCenterError("TRAINING_LOG_NOT_FOUND","training logs are unavailable",404)
    root=(PROJECT_ROOT/value/"logs").resolve()
    try: root.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc: raise service.TrainingCenterError("TRAINING_LOG_NOT_FOUND","training logs are unavailable",404) from exc
    if not root.is_dir() or root.is_symlink(): raise service.TrainingCenterError("TRAINING_LOG_NOT_FOUND","training logs are unavailable",404)
    return root


@router.get("/runs/{run_id}/logs", response_model=ApiResponse)
@router.get("/runs/{run_id}/logs/tail", response_model=ApiResponse)
def get_training_run_logs(run_id: str, after_cursor: str | None = None, level: str | None = None, source: str | None = None,
                          limit: int = Query(200, ge=1, le=1000),offset:int=Query(0,ge=0)) -> Any:
    try: return success_response(read_logs(_logs_root(run_id),source=source,level=level,cursor=after_cursor,limit=limit,offset=offset),"Redacted incremental training logs.")
    except service.TrainingCenterError as exc: return _error(exc)
    except TrainingLogError as exc: return error_response(str(exc),{"error_code":str(exc)},422)


@router.get("/runs/{run_id}/checkpoints", response_model=ApiResponse)
def get_training_run_checkpoints(run_id: str,limit:int=Query(500,ge=1,le=1000),offset:int=Query(0,ge=0)) -> Any:
    try: return success_response(checkpoint_service.list_checkpoints(run_id,limit,offset),"Registered training checkpoints.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.post("/checkpoints/{checkpoint_id}/verify", response_model=ApiResponse)
def verify_training_checkpoint(checkpoint_id: str) -> Any:
    try: return success_response(checkpoint_service.verify_training_checkpoint(checkpoint_id,require_resumable=False),"Checkpoint integrity verified.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.post("/runs/{run_id}/resume", response_model=ApiResponse, status_code=201)
def resume_training_run(run_id: str, payload: RunResumeAction) -> Any:
    try: return success_response(service.resume_run(run_id,payload.checkpoint_id,payload.expected_job_row_version,payload.requested_by,payload.note,payload.request_id,payload.target_total_epochs,payload.requested_resources.model_dump(mode="json") if payload.requested_resources else None),"New resume attempt queued.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.post("/runs/{run_id}/retry", response_model=ApiResponse, status_code=201)
def retry_training_run(run_id: str, payload: RunRetryAction) -> Any:
    try: return success_response(service.retry_run(run_id,payload.expected_job_row_version,payload.requested_by,payload.note,payload.request_id,payload.requested_resources.model_dump(mode="json") if payload.requested_resources else None),"New from-scratch retry attempt queued.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.post("/runs/{run_id}/cancel", response_model=ApiResponse)
def cancel_training_run(run_id: str, payload: JobAction) -> Any:
    try: return success_response(service.cancel_run(run_id,payload.expected_row_version,payload.actor_id,payload.request_id),"Cancellation state recorded.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.get("/jobs/{job_id}", response_model=ApiResponse)
def get_training_job(job_id: str) -> Any:
    try: return success_response(service.get_job(job_id), "Training job detail.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.patch("/jobs/{job_id}", response_model=ApiResponse)
def update_training_job(job_id: str, payload: TrainingJobUpdate) -> Any:
    try: return success_response(service.update_job(job_id, payload.model_dump()), "Training draft updated.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.post("/jobs/{job_id}/submit", response_model=ApiResponse)
def submit_training_job(job_id: str, payload: JobAction) -> Any:
    try:
        job = service.submit_job(job_id, payload.expected_row_version, payload.actor_id, payload.request_id)
        message = "Training job queued; no worker or training process was started." if job["status"] == "queued" else "Training job blocked by validation."
        return success_response(job, message)
    except service.TrainingCenterError as exc: return _error(exc)


@router.post("/jobs/{job_id}/cancel", response_model=ApiResponse)
def cancel_training_job(job_id: str, payload: JobAction) -> Any:
    try: return success_response(service.cancel_job(job_id, payload.expected_row_version, payload.actor_id, payload.request_id), "Cancellation state recorded.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.post("/jobs/{job_id}/archive", response_model=ApiResponse)
def archive_training_job(job_id: str, payload: JobAction) -> Any:
    try: return success_response(service.archive_job(job_id, payload.expected_row_version, payload.actor_id, payload.request_id), "Training job archived.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.get("/jobs/{job_id}/runs", response_model=ApiResponse)
def get_training_job_runs(job_id: str) -> Any:
    try: return success_response(service.list_job_runs(job_id), "Training job attempts.")
    except service.TrainingCenterError as exc: return _error(exc)


@router.get("/jobs/{job_id}/events", response_model=ApiResponse)
def get_training_job_events(job_id: str, limit: int = Query(500, ge=1, le=1000), offset: int = Query(0, ge=0)) -> Any:
    try: return success_response(service.list_events(job_id=job_id, limit=limit, offset=offset), "Training job events.")
    except service.TrainingCenterError as exc: return _error(exc)
