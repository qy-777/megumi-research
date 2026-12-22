#!/usr/bin/env python3
"""MEGUMI Refinement Ceiling v1.0 Disjoint 3-GPU Worker (P0a, P0b, P0c, P0d x 8 scenarios x 512 worlds)."""
import argparse, json, os, subprocess, time
from pathlib import Path

BASE = Path.home() / "megumi_refceil_v1"
BIN  = BASE / "bin" / "refceil_v1"
OUT  = BASE / "out"
LOGS = BASE / "logs"

EXPS = ["P0a", "P0b", "P0c", "P0d"]
SCENS = list(range(8)) # 8 scenarios x 512 worlds = 4,096 worlds total (256 dev / 128 val / 128 test)

def build_tasks(shard: int, num_shards: int):
    tasks = []
    # Run first 4 scenarios first, then scenarios 4..7
    for exp in EXPS:
        for sc in SCENS:
            for w0, n, fold in [(0, 256, "dev"), (256, 128, "val"), (384, 128, "test")]:
                tasks.append((exp, sc, fold, w0, n))
    return [t for i, t in enumerate(tasks) if i % num_shards == shard]

def save_state(p: Path, s: dict):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=2), encoding="utf-8")
    os.replace(tmp, p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--role", type=str, required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=3)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    sp = LOGS / f"state_{args.role}.json"
    tasks = build_tasks(args.shard, args.num_shards)

    st = {"role": args.role, "shard": args.shard, "start_ts": time.time(), "status": "running",
          "current_task": None, "done": 0, "total": len(tasks), "last_sec": 0.0, "errors": 0}
    save_state(sp, st)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    for exp, sc, fold, w0, n in tasks:
        key = f"{exp}_sc{sc:02d}_{fold}_w{w0}_{w0+n}"
        out_csv = OUT / f"{key}.csv"
        if out_csv.exists() and out_csv.stat().st_size > 100:
            st["done"] += 1
            continue
        tmp = OUT / f"{key}.{args.role}.tmp"
        st["current_task"] = key
        save_state(sp, st)
        t0 = time.time()
        res = subprocess.run([str(BIN), "--exp", exp, "--scen", str(sc), "--w0", str(w0), "--n", str(n), "--R", "16", "--T", "4096", "--out", str(tmp)],
                             env=env, capture_output=True, text=True)
        dt = time.time() - t0
        if res.returncode == 0 and tmp.exists():
            os.replace(tmp, out_csv)
            st["done"] += 1
            st["last_sec"] = round(dt, 2)
            print(f"[{args.role}] DONE {key} in {dt:.2f}s", flush=True)
        else:
            st["errors"] += 1
            if tmp.exists(): tmp.unlink()
            print(f"[{args.role}] ERR {key} rc={res.returncode} {res.stderr[:120]}", flush=True)
        save_state(sp, st)

    st["status"] = "finished"
    st["current_task"] = None
    save_state(sp, st)

if __name__ == "__main__":
    main()
