"""Restore legacy public-license-blocked PatchCore samples to human review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Restore review access without removing the public-dataset license blocker."
    )
    parser.add_argument("--apply", action="store_true", help="Apply changes. Default is dry-run.")
    args = parser.parse_args()

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from backend.app.database.sqlite import initialize_database
    from backend.app.services.patchcore_sample_service import restore_public_license_review_samples

    initialize_database()
    result = restore_public_license_review_samples(dry_run=not args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["dry_run"]:
        print("\nDry-run only. Run with --apply to restore the listed samples to human review.")
    else:
        print("\nListed samples restored to review; license blockers and dataset exclusion were preserved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
