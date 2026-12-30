#!/usr/bin/env python3
"""2-GPU Kaggle T4x2 shard-parallel launcher for `scopefork` (~2x speedup).

Splits manifest by `image_id` (keeping every image's P/N_u/CTX rows together on the same GPU
so pairs stay intact!), launches one subprocess per GPU, and merges JSONL outputs cleanly.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import load_manifest, save_manifest
from src.utils import write_checksums


def shard_manifest_by_image(manifest_path: str, num_gpus: int, work_dir: Path) -> List[Path]:
    samples = load_manifest(manifest_path)
    img_ids = sorted({s.image_id for s in samples})
    buckets: Dict[int, List] = {g: [] for g in range(num_gpus)}
    id_to_gpu = {iid: idx % num_gpus for idx, iid in enumerate(img_ids)}
    for s in samples:
        buckets[id_to_gpu[s.image_id]].append(s)
    shard_paths: List[Path] = []
    for g in range(num_gpus):
        sp = work_dir / f"manifest_shard_{g}.json"
        save_manifest(buckets[g], sp)
        shard_paths.append(sp)
    return shard_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard scopefork eval/gates across Kaggle T4x2.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--gate", default="g0", choices=["g0", "g1", "g2", "g3", "confirm"])
    parser.add_argument("--model-id", default="")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--num-gpus", type=int, default=2)
    parser.add_argument("--out-dir", default="./results/parallel")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / args.gate
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = shard_manifest_by_image(args.manifest, args.num_gpus, out_dir)

    procs = []
    shard_dirs = []
    for g, sp in enumerate(shards):
        sdir = out_dir / f"shard_{g}"
        sdir.mkdir(parents=True, exist_ok=True)
        shard_dirs.append(sdir)
        script = "scripts/run_eval.py" if args.gate == "confirm" else "scripts/run_gates.py"
        cmd = [
            sys.executable,
            script,
            "--config", args.config,
            "--manifest", str(sp),
            "--dtype", args.dtype,
            "--device", f"cuda:{g}",
            "--out-dir", str(sdir),
        ]
        if args.gate != "confirm":
            cmd.extend(["--gate", args.gate])
        if args.model_id:
            cmd.extend(["--model-id", args.model_id])
        print(f"[LAUNCH GPU {g}] {' '.join(cmd)}")
        procs.append(subprocess.Popen(cmd))

    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise SystemExit(f"One or more shards failed: return_codes={codes}")

    # Merge JSONL logs from shards
    merged_jsonl = out_dir / "merged.jsonl"
    with merged_jsonl.open("w", encoding="utf-8") as out_f:
        for sdir in shard_dirs:
            for jl in sorted(sdir.rglob("*.jsonl")):
                out_f.write(jl.read_text(encoding="utf-8"))
    write_checksums(out_dir, [merged_jsonl])
    print(f"[OK] All {args.num_gpus} shards completed. Merged log: {merged_jsonl}")


if __name__ == "__main__":
    main()
