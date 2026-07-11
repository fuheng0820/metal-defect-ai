"""Print recent realtime inspection history records."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    try:
        from src.services.storage_service import load_history

        records = load_history(limit=5)
        print(f"recent_history_count: {len(records)}")
        if not records:
            print("No realtime inspection history records found.")
            return 0

        latest = records[-1]
        print("latest_record:")
        print(f"  inspection_id: {latest.get('inspection_id')}")
        print(f"  risk_level: {latest.get('risk_level')}")
        print(f"  risk_score: {latest.get('risk_score')}")
        print(f"  predicted_area_ratio: {latest.get('predicted_area_ratio')}")
        print(f"  report_path: {latest.get('report_path')}")
        report_path = latest.get("report_path")
        if report_path and Path(str(report_path)).exists():
            Path(str(report_path)).read_text(encoding="utf-8")
            print("  report_readable: True")
        elif report_path:
            print("  report_readable: False")

        for index, record in enumerate(records, start=1):
            print(f"record_{index}:")
            print(f"  inspection_id: {record.get('inspection_id')}")
            print(f"  risk_level: {record.get('risk_level')}")
            print(f"  risk_score: {record.get('risk_score')}")
            print(f"  predicted_area_ratio: {record.get('predicted_area_ratio')}")
            print(f"  report_path: {record.get('report_path')}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: runtime history check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
