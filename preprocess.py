"""
MultiACT - one-time preprocessing of Argoverse 1.1.

One-time preprocessing of Argoverse 1.1 forecasting CSVs + HD map into
memory-mapped .npy arrays (one file per field, one row per scene). Training
then never touches pandas or the map API.

Approximate disk use (max_agents=32, max_lanes=160):
    train ~4.3 GB, val ~0.8 GB, test ~1.6 GB
Put data.cache_root on a drive with enough space.

Usage
-----
    python preprocess.py --config configs/multiact.yaml --split train
    python preprocess.py --config configs/multiact.yaml --split val
    python preprocess.py --config configs/multiact.yaml --split test

The map is loaded once in the parent process and shared with worker
processes through fork (copy-on-write), so RAM stays manageable.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from multiact.config import load_config
from multiact.data import cache_dir_for, split_dir_name
from multiact.scene import NUM_LANE_FLAGS, build_scene_from_csv

_AVM = None
_ARGS = None


def _work(item):
    i, path = item
    try:
        return i, build_scene_from_csv(path, _AVM, *_ARGS), None
    except Exception as e:  # reported and counted by the parent
        return i, None, f"{path}: {e}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Preprocess Argoverse 1.1 into a memmap cache")
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only first N files (debug)")
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override)
    d = cfg.data
    src_dir = os.path.join(d["root"], split_dir_name(cfg, args.split))
    files = sorted(glob.glob(os.path.join(src_dir, "*.csv")))
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit(f"No CSV files found in {src_dir}")

    obs, pred = int(d["obs_len"]), int(d["pred_len"])
    MA = int(d.get("cache_max_agents", d["max_agents"]))
    ML = int(d.get("cache_max_lanes", d["max_lanes"]))
    LP = int(d.get("lane_points", 10))
    radius = float(d.get("lane_radius", 100.0))
    T = obs + pred
    S = len(files)
    out_dir = cache_dir_for(cfg, args.split)
    os.makedirs(out_dir, exist_ok=True)

    spec = {
        "agents_xy": ((S, MA, T, 2), np.float32), "agents_valid": ((S, MA, T), np.bool_),
        "agents_type": ((S, MA), np.int8), "num_agents": ((S,), np.int16),
        "lanes_xy": ((S, ML, LP, 2), np.float16), "lanes_flags": ((S, ML, NUM_LANE_FLAGS), np.int8),
        "num_lanes": ((S,), np.int16), "origin": ((S, 2), np.float64),
        "city_id": ((S,), np.int8), "seq_id": ((S,), np.int64), "has_future": ((S,), np.bool_),
    }
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        os.remove(meta_path)  # mark incomplete while writing
    arrays = {k: np.lib.format.open_memmap(os.path.join(out_dir, k + ".npy"), mode="w+",
                                           dtype=dt, shape=shp) for k, (shp, dt) in spec.items()}

    global _AVM, _ARGS
    from multiact.utils import get_avm
    print("Loading Argoverse map ...", flush=True)
    _AVM = get_avm(d["root"])
    _ARGS = (obs, pred, MA, radius, ML, LP)

    workers = args.workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"Preprocessing {S} scenes from {src_dir} -> {out_dir} with {workers} workers", flush=True)
    t0, errors = time.time(), []
    items = list(enumerate(files))
    if workers > 1 and "fork" in mp.get_all_start_methods():
        ctx = mp.get_context("fork")
        pool = ctx.Pool(workers)
        it = pool.imap_unordered(_work, items, chunksize=64)
    else:
        pool, it = None, map(_work, items)
    for n, (i, scene, err) in enumerate(it, 1):
        if err is not None:
            errors.append(err)
        else:
            for k in spec:
                arrays[k][i] = scene[k]
        if n % 5000 == 0 or n == S:
            rate = n / max(time.time() - t0, 1e-6)
            print(f"  {n}/{S}  ({rate:.0f} scenes/s, ETA {(S - n) / rate / 60:.1f} min)", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    for a in arrays.values():
        a.flush()

    if errors:
        with open(os.path.join(out_dir, "errors.txt"), "w") as f:
            f.write("\n".join(errors))
        sys.exit(f"{len(errors)} scenes failed (see {out_dir}/errors.txt). Cache NOT marked complete.")

    meta = {"count": S, "obs_len": obs, "pred_len": pred, "max_agents": MA, "max_lanes": ML,
            "lane_points": LP, "lane_radius": radius, "split": args.split,
            "source": src_dir, "complete": True,
            "mean_agents": float(np.mean(arrays["num_agents"])),
            "mean_lanes": float(np.mean(arrays["num_lanes"]))}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. mean agents/scene={meta['mean_agents']:.1f}, "
          f"mean lanes/scene={meta['mean_lanes']:.1f}")


if __name__ == "__main__":
    main()
