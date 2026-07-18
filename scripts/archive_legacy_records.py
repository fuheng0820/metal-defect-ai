"""Archive legacy inference records without deleting artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive mock, retired-model, and pre-current detector records.")
    parser.add_argument("--apply", action="store_true", help="Actually mark records as legacy. Default is dry-run.")
    args = parser.parse_args()

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from backend.app.database.sqlite import initialize_database
    from backend.app.services.record_service import archive_legacy_records

    initialize_database()
    result = archive_legacy_records(dry_run=not args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["dry_run"]:
        print("\nDry-run only. Run with --apply to mark these records as legacy.")
    else:
        print("\nLegacy records archived. Artifacts were not deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
