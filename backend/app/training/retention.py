"""Conservative training-runtime retention preview and explicitly confirmed cleanup."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


PRESERVED_NAMES = {"best.pt", "last.pt", "recovery_last.pt", "artifact_manifest.json", "config_snapshot.json",
                   "dataset_manifest.json", "environment_snapshot.json", "taxonomy.json"}


def cleanup(runtime_root: Path, *, apply: bool = False, confirm: str | None = None,
            temporary_age_seconds: int = 86400) -> dict[str, Any]:
    root=runtime_root.resolve()
    if apply and confirm != "DELETE_CONTROLLED_TEMPORARY_FILES":
        raise ValueError("cleanup apply requires explicit confirmation")
    candidates=[]; cutoff=time.time()-max(3600,temporary_age_seconds)
    if not root.is_dir(): return {"mode":"apply" if apply else "dry-run","candidates":[],"deleted":0}
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file() or path.name in PRESERVED_NAMES: continue
        if not (path.name.endswith(".tmp") or "temporary" in path.parts or "tmp" in path.parts): continue
        resolved=path.resolve()
        try: resolved.relative_to(root)
        except ValueError: continue
        if path.stat().st_mtime > cutoff: continue
        candidates.append({"relative_path":resolved.relative_to(root).as_posix(),"size_bytes":path.stat().st_size,"reason":"expired_temporary"})
    deleted=0
    if apply:
        for item in candidates:
            target=(root/item["relative_path"]).resolve()
            try: target.relative_to(root)
            except ValueError: continue
            target.unlink(missing_ok=True);deleted+=1
    return {"mode":"apply" if apply else "dry-run","candidates":candidates,"deleted":deleted,
            "policy":{"succeeded_logs_days":90,"failed_cancelled_orphaned_logs_days":180,"audit":"long_term",
                      "best_and_last_resumable":"preserve","temporary_age_seconds":temporary_age_seconds}}
