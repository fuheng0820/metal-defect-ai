"""Prepare and invoke the fixed real evaluation adapter child process."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from backend.app.services import dataset_center_service as datasets
from backend.app.services import evaluation_platform_service as service
from backend.app.training.materialization import load_verified_manifest, materialize
from backend.app.utils.paths import RUNTIME_DIR


def evaluate(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Worker callback. The child receives only verified registered artifacts and frozen data."""
    run, artifact = service.verify_training_source(evaluation["source_run_id"], evaluation["source_artifact_id"])
    root = (RUNTIME_DIR / "evaluations" / evaluation["evaluation_id"]).resolve()
    for name in ("input", "logs", "predictions", "failure_cases", "metrics", "artifacts", "state"):
        (root / name).mkdir(parents=True, exist_ok=True)
    manifest_bytes, _ = datasets.read_manifest(evaluation["evaluation_dataset_version_id"])
    manifest_path = root / "input" / "dataset_manifest.json"
    manifest_path.write_bytes(manifest_bytes)
    manifest = load_verified_manifest(manifest_path, evaluation["evaluation_manifest_sha256"])
    materialized_split="val" if evaluation["evaluation_split"]=="validation" and evaluation["adapter_id"]=="yolo-v1" else ("validation" if evaluation["evaluation_split"]=="validation" else "test")
    selected=json.loads(json.dumps(manifest));selected["items"]=[item for item in selected["items"] if item.get("split")==evaluation["evaluation_split"]]
    normalized="validation" if evaluation["evaluation_split"]=="validation" else "test"
    for item in selected["items"]:item["split"]=normalized
    materialize(selected, root, evaluation["adapter_id"])
    if evaluation["adapter_id"]=="yolo-v1":
        dataset_yaml=root/"input"/"view"/"dataset.yaml";data=yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"));folder="val/images" if normalized=="validation" else "test/images"
        data.update({"train":folder,"val":folder,"test":folder});dataset_yaml.write_text(yaml.safe_dump(data,sort_keys=False,allow_unicode=True),encoding="utf-8")
    run_root = service._safe_run_root(run)
    model_path = (run_root / artifact["relative_path"]).resolve()
    context = {
        "schema_version":"evaluation-context-v1", "evaluation_id":evaluation["evaluation_id"],
        "adapter_id":evaluation["adapter_id"], "task_type":evaluation["task_type"],
        "evaluation_split":evaluation["evaluation_split"], "model_path":str(model_path),
        "materialized_split":materialized_split,
        "config":evaluation["config_snapshot"], "provisional":evaluation["provisional"],
        "sample_count":sum(item.get("split")==evaluation["evaluation_split"] for item in manifest["items"]),
        "engineering_smoke_only":bool(evaluation.get("extensions",{}).get("engineering_smoke_only")),
    }
    context_path=root/"state"/"context.json";context_path.write_text(json.dumps(context,sort_keys=True),encoding="utf-8")
    stdout_path=root/"logs"/"stdout.log";stderr_path=root/"logs"/"stderr.log"
    env={key:value for key,value in os.environ.items() if key.upper() not in {"API_KEY","OPENAI_API_KEY","DEEPSEEK_API_KEY"}}
    with stdout_path.open("wb") as stdout,stderr_path.open("wb") as stderr:
        completed=subprocess.run([sys.executable,"-m","backend.app.evaluation.real_evaluator_child","--context",str(context_path)],cwd=service.PROJECT_ROOT,
            env=env,stdout=stdout,stderr=stderr,timeout=60*60,check=False,shell=False)
    result_path=root/"state"/"result.json"
    if completed.returncode!=0 or not result_path.is_file():
        native=completed.returncode & 0xFFFFFFFF
        code="EVALUATION_NATIVE_PROCESS_CRASH" if native in {0xC0000409,0xC0000005} else "EVALUATION_ADAPTER_UNAVAILABLE"
        raise service.EvaluationError(code,"fixed evaluation adapter process exited without a valid result",422)
    result=json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status")!="succeeded":raise service.EvaluationError("EVALUATION_METRICS_INVALID","adapter result schema is invalid",422)
    result["environment"]={"python":platform.python_version(),"platform":platform.system(),"adapter_process":"isolated","return_code":completed.returncode}
    result.setdefault("artifacts",[]).extend([
        {"artifact_type":"evaluation_log","relative_path":"logs/stdout.log"},
        {"artifact_type":"evaluation_log","relative_path":"logs/stderr.log"},
        {"artifact_type":"dataset_manifest","relative_path":"input/dataset_manifest.json"},
    ])
    return result
