#!/usr/bin/env python3
"""MEGUMI 24h v3 Disjoint-Sharded Cloud Worker — Full 9 P0 + Deep Inventory (L/F/K/O/P)."""
import argparse, json, os, subprocess, time
from pathlib import Path

BASE = Path.home() / "megumi_24h_v3"
BIN = BASE / "bin"
OUT = BASE / "out"
LOGS = BASE / "logs"

PROBS = [
    ("H3", "v3_h3_audit",   None),
    ("A1", "v3_a1_routing", None),
    ("C2", "v3_c2_handoff", None),
    ("H1", "v3_h1_h2",      "H1"),
    ("M1", "v3_m1_m2",      "M1"),
    ("M2", "v3_m1_m2",      "M2"),
    ("A2", "v3_a2_c1",      "A2"),
    ("C1", "v3_a2_c1",      "C1"),
    ("H2", "v3_h1_h2",      "H2"),
]
STRUCT_ORDER = [0, 7, 4, 2, 1, 6, 5, 3]

def build_disjoint_tasks(shard_id: int, num_shards: int, chunk: int):
    all_tasks = []
    # Pack B (Main 9 P0 x 8 structures x 4,096 worlds)
    for s in STRUCT_ORDER:
        for prob, bname, parg in PROBS:
            for w0 in range(0, 4096, chunk):
                fold = "dev" if w0 < 2048 else ("val" if w0 < 3072 else "test")
                all_tasks.append(("B", prob, bname, parg, s, fold, w0, min(chunk, 4096 - w0)))
    # Deep inventory packs X, Y, Z, U, V, L, F, K, O, P (distinct world bands on dev/val)
    for pidx, pack in enumerate(["X", "Y", "Z", "U", "V", "L", "F", "K", "O", "P"], start=1):
        w_off = pidx * 10000
        for s in STRUCT_ORDER:
            for prob, bname, parg in PROBS:
                for w0 in range(0, 4096, chunk):
                    fold = "dev" if w0 < 2048 else ("val" if w0 < 3072 else "test")
                    all_tasks.append((pack, prob, bname, parg, s, fold, w_off + w0, min(chunk, 4096 - w0)))
    return [t for i, t in enumerate(all_tasks) if i % num_shards == shard_id]

def save_state(path: Path, state: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--role", type=str, required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--wall-hours", type=float, default=24.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    state_path = LOGS / f"state_{args.role}.json"

    start_ts = time.time()
    cutoff_s = (args.wall_hours * 3600.0) - 1200.0
    tasks = build_disjoint_tasks(args.shard, args.num_shards, args.chunk)

    state = {
        "version": "v3-wave2",
        "role": args.role,
        "shard": args.shard,
        "gpu": args.gpu,
        "start_ts": start_ts,
        "wall_seconds": int(args.wall_hours * 3600),
        "status": "running",
        "current_task": None,
        "completed_blocks": 0,
        "total_blocks_planned": len(tasks),
        "last_block_sec": 0.0,
        "last_write_ts": start_ts,
        "errors": 0,
    }
    save_state(state_path, state)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    for pack, prob, bname, parg, s, fold, w0, n in tasks:
        if time.time() - start_ts >= cutoff_s:
            state["status"] = "cutoff_reached"
            state["current_task"] = None
            save_state(state_path, state)
            return

        key = f"{pack}_{prob}_S{s:03b}_{fold}_w{w0}_{w0+n}"
        out_csv = OUT / f"{key}.csv"
        if out_csv.exists() and out_csv.stat().st_size > 100:
            state["completed_blocks"] += 1
            continue

        tmp_csv = OUT / f"{key}.{args.role}.tmp"
        cmd = [str(BIN / bname), "--struct", str(s), "--w0", str(w0), "--n", str(n), "--R", "16", "--T", "16384", "--out", str(tmp_csv)]
        if parg:
            cmd.extend(["--prob", parg])
        state["current_task"] = key
        save_state(state_path, state)

        t0 = time.time()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        expected_lines = n * 16 + 1
        ok = False
        if res.returncode == 0 and tmp_csv.exists():
            with tmp_csv.open("r", encoding="utf-8") as f:
                lines = sum(1 for _ in f)
            ok = (lines == expected_lines)

        if ok:
            os.replace(tmp_csv, out_csv)
            state["completed_blocks"] += 1
            state["last_block_sec"] = round(dt, 2)
            state["last_write_ts"] = time.time()
            print(f"[{args.role}] VERIFIED {key} in {dt:.2f}s", flush=True)
        else:
            state["errors"] += 1
            if tmp_csv.exists():
                tmp_csv.unlink()
            print(f"[{args.role}] FAILED {key} rc={res.returncode}", flush=True)
        save_state(state_path, state)

    state["status"] = "finished"
    state["current_task"] = None
    save_state(state_path, state)

if __name__ == "__main__":
    main()
