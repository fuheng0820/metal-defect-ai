"""Run offline single-image PatchCore inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.anomaly.patchcore_detector import PatchCoreDetector, PatchCoreError, save_heatmap  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-heatmap", action="store_true")
    parser.add_argument("--save-json", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        detector = PatchCoreDetector().load_model(args.model_dir, args.device)
        result = detector.infer(args.image)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.image.stem
        map_path = args.output_dir / f"{stem}_patchcore_anomaly_map.npy"
        np.save(map_path, result.anomaly_map, allow_pickle=False)
        heatmap_metadata = None
        if args.save_heatmap:
            heatmap_path = args.output_dir / f"{stem}_patchcore_anomaly_heatmap.png"
            heatmap_metadata = save_heatmap(result.anomaly_map, heatmap_path)  # type: ignore[arg-type]
            result.heatmap_path = str(heatmap_path.resolve())
        payload = result.to_dict()
        payload["anomaly_map_path"] = str(map_path.resolve())
        payload["heatmap_metadata"] = heatmap_metadata
        output = json.dumps(payload, ensure_ascii=False, indent=2)
        print(output)
        if args.save_json:
            with (args.output_dir / f"{stem}_patchcore_result.json").open("w", encoding="utf-8") as handle:
                handle.write(output + "\n")
        return 0
    except (PatchCoreError, OSError, ValueError) as exc:
        print(json.dumps({"executed": False, "status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
