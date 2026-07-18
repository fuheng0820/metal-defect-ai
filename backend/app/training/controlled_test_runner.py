"""Fixed child-process runner used only by isolated control-plane tests."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", required=True)
    args = parser.parse_args()
    path = Path(args.context).resolve()
    context = json.loads(path.read_text(encoding="utf-8"))
    behavior = context.get("behavior", "success")
    if behavior == "fail": return int(context.get("exit_code", 23))
    if behavior == "crash": raise RuntimeError("controlled test crash")
    if behavior in {"wait", "timeout"}:
        deadline = time.monotonic() + float(context.get("duration_seconds", 300))
        while time.monotonic() < deadline: time.sleep(0.1)
    result_path = path.parent / "result.json"
    result_path.write_text(json.dumps({"status": "succeeded", "metrics": {"controlled_test": 1}}), encoding="utf-8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
