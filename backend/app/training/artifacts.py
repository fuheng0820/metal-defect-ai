"""Safe TrainingArtifact registration and canonical manifest generation."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from backend.app.database.sqlite import get_connection
from backend.app.training.control_plane import ControlPlaneError, now
from backend.app.utils.paths import PROJECT_ROOT


def sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()


def _safe_file(run_root:Path,path:Path)->Path:
    resolved=path.resolve()
    try: resolved.relative_to(run_root.resolve())
    except ValueError as exc: raise ControlPlaneError("TRAINING_ARTIFACT_HASH_FAILED","artifact escaped run root") from exc
    if path.is_symlink() or not resolved.is_file(): raise ControlPlaneError("TRAINING_ARTIFACT_MISSING","artifact is missing or is a symbolic link")
    return resolved


def register_artifacts(run_id:str,run_root:Path,specs:list[dict[str,Any]],required:set[str])->tuple[list[dict[str,Any]],str]:
    records=[]
    for spec in specs:
        relative=Path(str(spec["relative_path"]))
        if relative.is_absolute() or ".." in relative.parts: raise ControlPlaneError("TRAINING_ARTIFACT_HASH_FAILED","artifact path is unsafe")
        path=_safe_file(run_root,run_root/relative)
        records.append({"artifact_id":f"TART_{uuid.uuid4().hex[:16].upper()}","run_id":run_id,"artifact_type":spec["artifact_type"],
            "relative_path":relative.as_posix(),"sha256":sha256_file(path),"size_bytes":path.stat().st_size,"created_at":now(),
            "public_visibility":"private","retention_policy":str(spec.get("retention_policy","training-run-v1")),"metadata":spec.get("metadata",{})})
    present={item["artifact_type"] for item in records}
    if not required<=present: raise ControlPlaneError("TRAINING_ARTIFACT_MISSING","required training artifacts are missing")
    material=[{key:item[key] for key in ("artifact_type","relative_path","sha256","size_bytes")} for item in sorted(records,key=lambda x:x["relative_path"])]
    manifest_path=run_root/"artifacts"/"artifact_manifest.json"
    manifest_temp=manifest_path.with_suffix(".json.tmp")
    with manifest_temp.open("w",encoding="utf-8") as handle:
        handle.write(json.dumps({"schema_version":"training-artifact-manifest-v1","run_id":run_id,"artifacts":material},sort_keys=True,separators=(",",":")))
        handle.flush()
    manifest_temp.replace(manifest_path)
    manifest={"artifact_id":f"TART_{uuid.uuid4().hex[:16].upper()}","run_id":run_id,"artifact_type":"artifact_manifest","relative_path":"artifacts/artifact_manifest.json",
        "sha256":sha256_file(manifest_path),"size_bytes":manifest_path.stat().st_size,"created_at":now(),"public_visibility":"private","retention_policy":"training-run-v1","metadata":{}}
    records.append(manifest)
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        for item in records:
            existing=connection.execute("SELECT artifact_id,sha256,size_bytes FROM training_artifacts WHERE run_id=? AND relative_path=?",(run_id,item["relative_path"])).fetchone()
            if existing:
                if existing["sha256"] != item["sha256"] or existing["size_bytes"] != item["size_bytes"]:
                    raise ControlPlaneError("TRAINING_ARTIFACT_HASH_FAILED","registered artifact changed")
                item["artifact_id"]=existing["artifact_id"]
                continue
            connection.execute("""INSERT INTO training_artifacts(artifact_id,run_id,artifact_type,relative_path,sha256,size_bytes,created_at,public_visibility,retention_policy,metadata_json,row_version)
                VALUES(?,?,?,?,?,?,?,?,?,?,1)""",(item["artifact_id"],item["run_id"],item["artifact_type"],item["relative_path"],item["sha256"],item["size_bytes"],item["created_at"],item["public_visibility"],item["retention_policy"],json.dumps(item["metadata"],sort_keys=True)))
    return records,manifest["sha256"]


def list_artifacts(run_id:str,limit:int=500,offset:int=0)->list[dict[str,Any]]:
    with get_connection() as connection: rows=connection.execute("SELECT * FROM training_artifacts WHERE run_id=? ORDER BY relative_path LIMIT ? OFFSET ?",(run_id,min(max(limit,1),1000),max(offset,0))).fetchall()
    return [dict(row) for row in rows]
