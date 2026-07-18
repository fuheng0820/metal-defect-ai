"""Read-only acceptance test for AgentContextV1 assembly and aggregate API."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.api import agent_context_api
from backend.app.main import app
from backend.app.services import agent_context_service, patchcore_experiment_service, record_service
from backend.app.utils.paths import DATABASE_PATH


RAW_KEYS = {
    "result_json", "result_v1_json", "payload_json", "snapshot_json",
    "metadata_json", "metrics_json", "report_path", "detail",
}
PRIVATE_PATH_KEYS = {
    "source_path", "weights_path", "artifact_path", "image_path",
    "dataset_path", "dataset_root", "temp_path", "path",
}
ABSOLUTE_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|tmp|var|Users|root|opt|srv|mnt)/)")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_public(value: Any, location: str = "context") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in RAW_KEYS:
                raise AssertionError(f"raw field leaked at {location}.{key}")
            if key in PRIVATE_PATH_KEYS and item not in (None, ""):
                raise AssertionError(f"private path leaked at {location}.{key}")
            assert_public(item, f"{location}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            assert_public(item, f"{location}[{index}]")
        return
    if isinstance(value, str) and ABSOLUTE_PATH.search(value):
        raise AssertionError(f"absolute path leaked at {location}")


async def assert_http_api(record_id: str) -> None:
    # ASGITransport does not run the app lifespan, so database initialization
    # and migrations are deliberately excluded from this read-only test.
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            f"/api/agent-contexts/records/{record_id}",
            params={"request_id": "acceptance-http"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["success"] is True
        assert payload["data"]["selected_record_id"] == record_id
        assert_public(payload["data"])

        missing = await client.get("/api/agent-contexts/records/REC_DOES_NOT_EXIST")
        assert missing.status_code == 404
        assert missing.json()["data"] == {}


def main() -> None:
    before = digest(DATABASE_PATH)
    records = record_service.search_records(page=1, page_size=1)
    assert records["items"], "a real inspection record is required"
    record_id = records["items"][0]["record_id"]

    record_context = agent_context_service.build_record_context(
        record_id,
        request_id="acceptance-record",
    )
    assert record_context.selected_record_id == record_id
    assert record_context.inspection_result is not None
    assert record_context.evidence_refs
    assert record_context.report_summary is not None
    assert record_context.access_scope.database_write is False
    assert record_context.access_scope.external_side_effects is False
    assert_public(record_context.model_dump(mode="json"))

    runs = patchcore_experiment_service.list_runs(limit=1)
    if runs["items"]:
        run_id = runs["items"][0]["run_id"]
        experiment_context = agent_context_service.build_experiment_context(
            run_id,
            request_id="acceptance-experiment",
        )
        summary = experiment_context.patchcore_summary
        assert summary is not None
        assert summary.score_semantics == "raw_patch_distance_not_probability_or_unknown_defect_label"
        assert summary.model_active is False
        assert summary.model_validated is False
        assert_public(experiment_context.model_dump(mode="json"))

        combined = agent_context_service.build_combined_context(
            record_id=record_id,
            experiment_run_id=run_id,
            include_system=True,
            query="汇总检测、实验和系统状态",
            request_id="acceptance-combined",
        )
        assert combined.inspection_result is not None
        assert combined.patchcore_summary is not None
        assert combined.system_status is not None
        assert_public(combined.model_dump(mode="json"))

    system_context = agent_context_service.build_system_context(
        request_id="acceptance-system",
        operation_log_limit=3,
    )
    assert system_context.system_status is not None
    logs = system_context.extensions.get("operation_logs") or []
    assert all(set(item).issubset({"log_id", "action", "operator", "created_at"}) for item in logs)
    assert_public(system_context.model_dump(mode="json"))

    envelope = agent_context_api.record_context(
        record_id,
        query="解释当前记录",
        request_id="acceptance-api",
        include_system=False,
    )
    assert envelope["success"] is True
    assert envelope["data"]["context_version"] == "1.0"
    assert_public(envelope["data"])

    missing = agent_context_api.record_context(
        "REC_DOES_NOT_EXIST",
        query="解释不存在的记录",
        request_id="acceptance-missing",
        include_system=False,
    )
    assert missing.status_code == 404
    missing_body = json.loads(bytes(missing.body))
    assert missing_body["success"] is False and missing_body["data"] == {}

    asyncio.run(assert_http_api(record_id))

    after = digest(DATABASE_PATH)
    assert before == after, "AgentContext read path changed the business database"
    print(f"AgentContext service/API acceptance: PASS record={record_id} db_sha256={after}")


if __name__ == "__main__":
    main()
