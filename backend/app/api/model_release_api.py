"""Controlled ModelRelease, assignment, and immutable registry APIs."""
from __future__ import annotations
from fastapi import APIRouter,Query
from backend.app.schemas.model_release import ReleaseAction,ReleaseCreate
from backend.app.services import model_release_service as service
from backend.app.utils.response import error_response,success_response
router=APIRouter(tags=["model-releases"])
def _error(exc):return error_response(str(exc),{"error_code":exc.code,**exc.details},exc.status_code)
@router.post("/api/model-releases",status_code=201)
def create(payload:ReleaseCreate):
    try:return success_response(service.create_release(payload.model_dump(mode="json")),"Release draft created; no model was activated.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.get("/api/model-releases")
def listing(status:str|None=None,task_type:str|None=None,model_family:str|None=None,target_environment:str|None=None,candidate_id:str|None=None,limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0)):return success_response(service.list_releases(locals(),limit,offset),"Controlled model releases.")
@router.get("/api/model-releases/{release_id}")
def get(release_id:str):
    try:return success_response(service.get_release(release_id),"Model release.")
    except service.ModelReleaseError as exc:return _error(exc)
def _action(operation,release_id,payload,message):
    try:return success_response(operation(release_id,payload.expected_row_version,payload.actor_id,payload.request_id),message)
    except service.ModelReleaseError as exc:return _error(exc)
@router.post("/api/model-releases/{release_id}/validate")
def validate(release_id:str,payload:ReleaseAction):return _action(service.validate_release,release_id,payload,"Release evidence validated.")
@router.post("/api/model-releases/{release_id}/register")
def register(release_id:str,payload:ReleaseAction):return _action(service.register_release,release_id,payload,"Immutable model registered; active model unchanged.")
@router.post("/api/model-releases/{release_id}/stage")
def stage(release_id:str,payload:ReleaseAction):return _action(service.stage_release,release_id,payload,"Staging self-test passed; active model unchanged.")
@router.post("/api/model-releases/{release_id}/activate")
def activate(release_id:str,payload:ReleaseAction):
    try:return success_response(service.activate_release(release_id,payload.expected_row_version,payload.expected_assignment_version,payload.actor_id,payload.request_id),"Controlled activation completed.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.post("/api/model-releases/{release_id}/rollback")
def rollback(release_id:str,payload:ReleaseAction):
    try:return success_response(service.rollback_release(release_id,payload.expected_row_version,payload.expected_assignment_version,payload.target_release_id,payload.actor_id,payload.request_id),"Explicit rollback completed.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.post("/api/model-releases/{release_id}/archive")
def archive(release_id:str,payload:ReleaseAction):return _action(service.archive_release,release_id,payload,"Release archived; history retained.")
@router.get("/api/model-releases/{release_id}/events")
def events(release_id:str):
    try:return success_response(service.list_events(release_id),"Append-only release events.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.get("/api/model-releases/{release_id}/attempts")
def attempts(release_id:str):
    try:return success_response(service.list_attempts(release_id),"Activation attempts.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.get("/api/model-assignments")
def assignments():return success_response(service.list_assignments(),"Active assignments and legacy compatibility.")
@router.get("/api/model-assignments/{slot}")
def assignment(slot:str):
    try:return success_response(service.get_assignment(slot),"Active model slot.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.get("/api/model-registry")
def registry():return success_response(service.list_registry(),"Registered and legacy models.")
@router.get("/api/model-registry/{model_id}/{version}")
def registry_version(model_id:str,version:str):
    try:return success_response(service.verify_registry(model_id,version),"Registry manifest summary.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.post("/api/model-registry/{model_id}/{version}/verify")
def verify_registry(model_id:str,version:str):
    try:return success_response(service.verify_registry(model_id,version),"Registry files verified.")
    except service.ModelReleaseError as exc:return _error(exc)
@router.get("/api/model-release/config")
def release_config():
    try:
        cfg=service.config();return success_response({key:cfg.get(key) for key in ("release_enabled","activation_enabled","require_authenticated_actor","allowed_target_environments","allowed_slots","adapter_versions")},"Release safety configuration.")
    except service.ModelReleaseError as exc:return _error(exc)
