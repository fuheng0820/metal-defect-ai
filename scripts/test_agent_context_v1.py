"""Pure-memory acceptance checks for the read-only agent input contract."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.agent_context import (
    AccessScopeV1,
    AgentContextV1,
    CaseSummaryV1,
    DataFreshnessV1,
    EvidenceConfidence,
    EvidenceRef,
    PatchCoreSummaryV1,
    RiskSummaryV1,
)
from backend.app.schemas.inspection_result import ArtifactReference, ArtifactSet, ImageInfo, InspectionResultV1


NOW = datetime(2026, 7, 16, 10, 0, tzinfo=timezone.utc)


def expect_validation_error(factory, label: str) -> None:
    try:
        factory()
    except ValidationError:
        return
    raise AssertionError(f"expected validation failure: {label}")


def evidence(evidence_id: str = "EV_record.risk") -> EvidenceRef:
    return EvidenceRef(
        evidence_id=evidence_id,
        evidence_type="direct_field",
        source_entity="inspection_result",
        source_id="record-001",
        field_path="$.risk.score",
        display_label="记录级风险分",
        value_summary="风险分 0.42；仅表示启发式复核优先级。",
        artifact_url="/storage/results/record-001/overlay.jpg",
        created_at=NOW,
        confidence=EvidenceConfidence(level="high", basis="direct_field"),
        limitations=["不是产品合格判定，也不是概率。"],
    )


def valid_context() -> AgentContextV1:
    item = evidence()
    return AgentContextV1(
        request_id="request-001",
        query="解释当前检测结果",
        selected_record_id="record-001",
        inspection_result=InspectionResultV1(
            record_id="record-001",
            created_at=NOW,
            status="succeeded",
            image=ImageInfo(filename="demo.jpg", source_url="/storage/uploads/demo.jpg"),
            artifacts=ArtifactSet(
                result_overlay=ArtifactReference(url=item.artifact_url, kind="result_overlay")
            ),
        ),
        risk_summary=RiskSummaryV1(
            evidence_ids=[item.evidence_id],
            score=0.42,
            level="medium",
            review_required=True,
            factor_labels=["存在需复核的检测结果"],
        ),
        evidence_refs=[item],
        data_freshness=DataFreshnessV1(
            assembled_at=NOW,
            source_observed_at={"inspection_result": NOW},
        ),
        access_scope=AccessScopeV1(allowed_sources=["inspection_result"]),
    )


def main() -> None:
    context = valid_context()
    assert context.context_version == "1.0"
    assert context.access_scope.mode == "read_only"
    assert context.risk_summary is not None
    assert context.risk_summary.score_semantics == "heuristic_review_priority_not_product_acceptance"
    assert context.evidence_refs[0].confidence.is_probability is False

    schema = AgentContextV1.model_json_schema()
    required = set(schema["required"])
    assert {"request_id", "query", "data_freshness"}.issubset(required)
    assert "evidence_refs" in schema["properties"]

    expect_validation_error(
        lambda: valid_context().model_copy(
            update={"extensions": {"payload_json": {"private": True}}}
        ).__class__.model_validate(
            valid_context().model_copy(update={"extensions": {"payload_json": {"private": True}}}).model_dump()
        ),
        "raw payload_json",
    )
    expect_validation_error(
        lambda: EvidenceRef(
            **{
                **evidence().model_dump(),
                "value_summary": r"内部文件位于 C:\\server\\record.json",
            }
        ),
        "Windows absolute path",
    )
    expect_validation_error(
        lambda: EvidenceRef(
            **{
                **evidence().model_dump(),
                "value_summary": "内部文件位于 /home/service/record.json",
            }
        ),
        "Unix absolute path",
    )
    expect_validation_error(
        lambda: EvidenceRef(
            **{
                **evidence().model_dump(),
                "field_path": "$.result_json.risk",
            }
        ),
        "raw JSON field path",
    )
    expect_validation_error(
        lambda: AgentContextV1.model_validate(
            {
                **valid_context().model_dump(),
                "risk_summary": {
                    **valid_context().risk_summary.model_dump(),
                    "evidence_ids": ["EV_missing.source"],
                },
            }
        ),
        "unresolved evidence reference",
    )
    expect_validation_error(
        lambda: AgentContextV1.model_validate(
            {
                **valid_context().model_dump(),
                "inspection_result": {
                    **valid_context().inspection_result.model_dump(),
                    "image": {
                        **valid_context().inspection_result.image.model_dump(),
                        "source_path": r"C:\\private\\demo.jpg",
                    },
                },
            }
        ),
        "private source path",
    )
    expect_validation_error(
        lambda: AgentContextV1.model_validate(
            {
                **valid_context().model_dump(),
                "warnings": [r"调试文件位于 C:\\private\\trace.json"],
            }
        ),
        "private path in warning",
    )
    expect_validation_error(
        lambda: RiskSummaryV1(
            evidence_ids=["EV_record.risk"],
            score_semantics="defect_probability",
        ),
        "risk score interpreted as probability",
    )
    expect_validation_error(
        lambda: CaseSummaryV1(
            evidence_ids=["EV_case.summary"],
            case_id="case-1",
            record_id="record-1",
            review_id="review-1",
            candidate_id="candidate-1",
            case_version=1,
            status="published",
            case_type="reference",
            evidence_status="sufficient",
            training_relevance="recommended",
            authoritative_standard=True,
        ),
        "case treated as authoritative standard",
    )
    expect_validation_error(
        lambda: PatchCoreSummaryV1(
            evidence_ids=["EV_patchcore.score"],
            run_id="run-1",
            model_id="model-1",
            status="succeeded",
            score_semantics="unknown_defect_probability",
        ),
        "PatchCore score interpreted as unknown defect",
    )
    expect_validation_error(
        lambda: AccessScopeV1(database_write=True),
        "database write enabled",
    )
    print("AgentContextV1 pure-memory acceptance: PASS")


if __name__ == "__main__":
    main()
