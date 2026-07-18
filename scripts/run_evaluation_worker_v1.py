"""Independent evaluation Worker. This process does not import or host FastAPI."""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:sys.path.insert(0,str(PROJECT_ROOT))

from backend.app.database import sqlite as database
from backend.app.evaluation.real_evaluator import evaluate
from backend.app.evaluation.worker import claim_next_evaluation,execute_claim,reconcile_orphaned
from backend.app.training import control_plane


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--database",type=Path);parser.add_argument("--once",action="store_true");parser.add_argument("--poll-interval",type=float,default=2.0);parser.add_argument("--worker-id",default="LOCAL_EVALUATION_WORKER")
    args=parser.parse_args()
    if args.database:database.DATABASE_PATH=args.database.expanduser().resolve()
    database.initialize_database();instance=f"EPROC_{uuid.uuid4().hex[:16].upper()}";config=control_plane.load_config();capabilities=control_plane.probe_capabilities()
    control_plane.register_worker(args.worker_id,instance,"local-evaluation-worker",capabilities,config);reconcile_orphaned(int(config.get("worker_stale_after_seconds",90)))
    while True:
        control_plane.heartbeat(args.worker_id,instance,int(config.get("lease_ttl_seconds",45)))
        claim=claim_next_evaluation(args.worker_id,instance,int(config.get("lease_ttl_seconds",45)))
        if claim:execute_claim(claim,evaluate)
        if args.once:return 0
        time.sleep(max(.2,min(args.poll_interval,30)))


if __name__=="__main__":raise SystemExit(main())
