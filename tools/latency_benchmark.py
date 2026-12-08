"""
MultiACT - computational cost

Measures, on the GPU it runs on:
  A. model size: parameters, and the floating-point operations of one forward pass
     (matrix multiplications counted by torch.utils.flop_counter) for a full scene;
  B. prediction latency, batch 1, for
       - a full synthetic scene (32 agents x 160 lanes, every agent fully observed), with and without lanes;
       - real Argoverse 1.1 validation scenes (their own numbers of agents and lanes);
     as GPU time (CUDA events around the forward pass) and as end-to-end time
     (CPU preprocessing + host->GPU copy + forward + GPU->host copy);
  C. throughput (scenes per second) and peak GPU memory for batch sizes 1, 8, 32, 64;
  D. the deployment case on the real-world Autoware log: at every frame, every road user
     present is predicted (each in its own scene with its nearest neighbours, OTHERS role,
     no map, the protocol of tools/realworld_eval.py but using only the past, as on the vehicle);
     the time per frame is split into scene building, preprocessing, copy, forward and
     back-transform to the vehicle frame;
  E. agreement check: largest difference between the fp32 and the mixed-precision predictions.

Both precisions are timed: fp32 and the mixed precision used for every evaluation in the
paper (bfloat16 autocast; float16 where bfloat16 is not supported).

Detection and tracking times are NOT measured here: this is the prediction model only.

Outputs (--out-dir): latency_summary.csv, latency_realworld_frames.csv, latency_report.json,
and the same summary printed on screen.

Usage
-----
python tools/latency_benchmark.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --csv tracking_output.csv --out-dir runs/latency
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiact.config import load_config                                                    # noqa: E402
from multiact.data import ArgoverseDataset, collate_fn, local_to_world, to_device  # noqa: E402
from multiact.scene import empty_scene                                             # noqa: E402
from multiact.utils import load_model as build_model             # noqa: E402
from realworld_eval import load_log                                                   # noqa: E402


# ---------------------------------------------------------------------------------------- helpers
def hardware():
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "os": platform.platform()}
    try:
        info["cpu"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
        info["cpu_threads"] = os.cpu_count()
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 2 ** 30, 1))
        try:
            info["nvidia_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                   capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
    return info


def stats(ms):
    ms = np.asarray(ms, float)
    return {"mean_ms": ms.mean(), "std_ms": ms.std(), "p50_ms": np.percentile(ms, 50),
            "p95_ms": np.percentile(ms, 95), "p99_ms": np.percentile(ms, 99), "max_ms": ms.max(), "n": len(ms)}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


class Timer:
    """GPU time with CUDA events (falls back to wall time on CPU)."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def __enter__(self):
        if self.cuda:
            self.a, self.b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            self.a.record()
        else:
            self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            self.b.record()
            torch.cuda.synchronize()
            self.ms = self.a.elapsed_time(self.b)
        else:
            self.ms = (time.perf_counter() - self.t) * 1e3


def make_transformer(mcfg):
    ds = ArgoverseDataset.__new__(ArgoverseDataset)
    ds.obs_len, ds.max_agents = int(mcfg.data["obs_len"]), int(mcfg.data["max_agents"])
    ds.scale = float(mcfg.data["coordinate_scale"])
    return ds


def synthetic_scene(rng, n_agents, n_lanes, obs, pred, lane_points):
    """A plausible full scene: agents on straight-ish paths, lanes as 18 m polylines within 100 m."""
    s = empty_scene(n_agents, obs + pred, max(n_lanes, 1), lane_points)
    t = np.arange(obs + pred) - (obs - 1)
    for a in range(n_agents):
        p0 = np.zeros(2) if a == 0 else rng.uniform(-50, 50, 2)
        th, v = rng.uniform(0, 2 * np.pi), rng.uniform(0.5, 15)
        s["agents_xy"][a] = (p0 + np.outer(t * 0.1 * v, [np.cos(th), np.sin(th)])).astype(np.float32)
        s["agents_valid"][a] = True
        s["agents_type"][a] = 0 if a == 0 else 2
    s["num_agents"] = n_agents
    for j in range(n_lanes):
        p0, th = rng.uniform(-100, 100, 2), rng.uniform(0, 2 * np.pi)
        s["lanes_xy"][j] = (p0 + np.outer(np.linspace(0, 18, lane_points), [np.cos(th), np.sin(th)])).astype(np.float16)
    s["num_lanes"] = n_lanes
    if n_lanes == 0:
        s["lanes_xy"] = np.zeros((0, lane_points, 2), np.float16)
        s["lanes_flags"] = np.zeros((0, 4), np.int8)
    s["has_future"] = False
    return s


def forward(model, batch, device, amp_dtype):
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                                enabled=amp_dtype is not None):
        return model(batch)


def time_forward(model, items, device, amp_dtype, warmup, iters):
    """Batch of fixed items: GPU forward time and end-to-end (collate + copy + forward + copy back)."""
    gpu, e2e = [], []
    for it in range(warmup + iters):
        t0 = time.perf_counter()
        batch = to_device(collate_fn(items), device)
        with Timer(device) as tm:
            out = forward(model, batch, device, amp_dtype)
        traj = out["traj"].float().cpu()
        _ = out["conf_logp"].float().cpu()
        sync(device)
        if it >= warmup:
            gpu.append(tm.ms)
            e2e.append((time.perf_counter() - t0) * 1e3)
    return gpu, e2e, traj


def flops_per_scene(model, item, device):
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    batch = to_device(collate_fn([item]), device)
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        model(batch)
    return fc.get_total_flops()


# -------------------------------------------------------------------------- real-world deployment
def deployment_scenes(xy, valid, t, obs, pred, max_agents, min_hist=2):
    """Every track present at frame t with >= min_hist observed history frames, each in its own scene
    (itself in slot 0, OTHERS role, nearest tracks present at t as neighbours, no lanes, past only)."""
    lo = t - obs + 1
    hv = valid[:, lo:t + 1]
    present = np.where(valid[:, t])[0]
    targets = [a for a in present if hv[a].sum() >= min_hist]
    scenes = []
    for a in targets:
        org = xy[a, t].copy()
        d = np.linalg.norm(xy[present, t] - org, axis=1)
        ids = [a] + [i for i in present[np.argsort(d)] if i != a][:max_agents - 1]
        s = empty_scene(max_agents, obs + pred, 1, 2)
        s["agents_xy"][:len(ids), :obs] = (xy[ids, lo:t + 1] - org).astype(np.float32)
        s["agents_valid"][:len(ids), :obs] = hv[ids]
        s["agents_xy"][:len(ids)] *= s["agents_valid"][:len(ids), :, None]
        s["agents_type"][:len(ids)] = 2
        s["num_agents"] = len(ids)
        s["lanes_xy"] = np.zeros((0, 2, 2), np.float32)
        s["lanes_flags"] = np.zeros((0, 4), np.int8)
        s["num_lanes"] = 0
        s["origin"] = org
        s["has_future"] = False
        scenes.append(s)
    return scenes


def run_realworld(model, ds, xy, valid, device, amp_dtype, obs, pred, max_agents, stride, warmup_frames=20):
    rows = []
    frames = list(range(obs - 1, xy.shape[1], stride))
    for n, t in enumerate(frames):
        sync(device)
        t0 = time.perf_counter()
        scenes = deployment_scenes(xy, valid, t, obs, pred, max_agents)
        t1 = time.perf_counter()
        if not scenes:
            continue
        items = [ds._transform(s) for s in scenes]
        batch = collate_fn(items)
        t2 = time.perf_counter()
        batch = to_device(batch, device)
        sync(device)
        t3 = time.perf_counter()
        with Timer(device) as tm:
            out = forward(model, batch, device, amp_dtype)
        t4 = time.perf_counter()
        traj = out["traj"][:, 0].float().cpu().numpy()
        logp = out["conf_logp"][:, 0].float().cpu().numpy()
        t5 = time.perf_counter()
        world = [local_to_world(traj[i], it["norm_params"]) for i, it in enumerate(items)]   # noqa: F841
        _ = np.exp(logp)
        t6 = time.perf_counter()
        if n >= warmup_frames:
            rows.append({"frame": t, "road_users": len(scenes),
                         "build_ms": (t1 - t0) * 1e3, "preprocess_ms": (t2 - t1) * 1e3, "h2d_ms": (t3 - t2) * 1e3,
                         "forward_gpu_ms": tm.ms, "forward_wall_ms": (t4 - t3) * 1e3,
                         "d2h_ms": (t5 - t4) * 1e3, "to_world_ms": (t6 - t5) * 1e3, "total_ms": (t6 - t0) * 1e3})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", default=None, help="Autoware tracking_output.csv (deployment benchmark D)")
    ap.add_argument("--val-scenes", type=int, default=1000, help="Argoverse validation scenes for B (0 = skip)")
    ap.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 8, 32, 64])
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rw-stride", type=int, default=1, help="frame stride over the real-world log")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="runs/latency")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = load_config(args.config, args.override)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    model, mcfg = build_model(cfg, args.ckpt, device)
    obs, pred = int(mcfg.data["obs_len"]), int(mcfg.data["pred_len"])
    MA, ML, LP = int(mcfg.data["max_agents"]), int(mcfg.data["max_lanes"]), int(mcfg.data.get("lane_points", 10))
    ds = make_transformer(mcfg)
    rng = np.random.default_rng(0)

    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        precisions = [("fp32", None), ("mixed-" + str(amp).split(".")[-1], amp)]
    else:                                      # CPU run = functional test only; mixed precision is a GPU setting
        amp = None
        precisions = [("fp32", None)]
    report = {"hardware": hardware(), "device": str(device),
              "params": int(sum(p.numel() for p in model.parameters())), "settings": vars(args)}
    rows = []
    print("\n== MultiACT computational cost ==")
    for k, v in report["hardware"].items():
        print(f"  {k}: {v}")
    print(f"  parameters: {report['params']:,}")

    full = ds._transform(synthetic_scene(rng, MA, ML, obs, pred, LP))
    nomap = ds._transform(synthetic_scene(rng, MA, 0, obs, pred, LP))
    fl = flops_per_scene(model, full, device)
    fl0 = flops_per_scene(model, nomap, device)
    report["gflops_full_scene"] = fl / 1e9 if fl else None
    report["gflops_no_map_scene"] = fl0 / 1e9 if fl0 else None
    if fl:
        print(f"  GFLOPs per forward pass: full scene {fl / 1e9:.2f}, no map {fl0 / 1e9:.2f} "
              f"(matrix multiplications, 32 agents, {ML} lanes)")

    # ---- E: fp32 vs mixed precision agreement
    if amp is not None:
        b = to_device(collate_fn([full]), device)
        d = (forward(model, b, device, None)["traj"].float() - forward(model, b, device, amp)["traj"].float()).abs().max()
        report["max_abs_diff_fp32_vs_mixed_m"] = float(d) * ds.scale
        print(f"  largest fp32 vs mixed-precision difference in predicted positions: {float(d) * ds.scale:.4f} m")

    # ---- B/C: synthetic full scene and map-free scene, batch sizes
    for pname, dt in precisions:
        for label, item in (("synthetic 32 agents x %d lanes" % ML, full), ("synthetic 32 agents, no map", nomap)):
            for bs in args.batch_sizes:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                gpu, e2e, _ = time_forward(model, [item] * bs, device, dt, args.warmup, args.iters)
                mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else float("nan")
                g, e = stats(gpu), stats(e2e)
                rows.append({"case": label, "precision": pname, "batch": bs,
                             **{"gpu_" + k: v for k, v in g.items()}, **{"e2e_" + k: v for k, v in e.items()},
                             "scenes_per_s": bs / (e["mean_ms"] / 1e3), "peak_gpu_mem_mb": mem})
                print(f"  [{pname:>14}] {label:34s} batch {bs:3d}: GPU {g['mean_ms']:7.2f} ms (p95 {g['p95_ms']:7.2f}), "
                      f"end-to-end {e['mean_ms']:7.2f} ms, {bs / (e['mean_ms'] / 1e3):8.1f} scenes/s, "
                      f"peak memory {mem:7.1f} MB")

    # ---- B: real Argoverse validation scenes, batch 1
    if args.val_scenes > 0:
        try:
            val = ArgoverseDataset(cfg, split="val", max_scenes=args.val_scenes)
        except Exception as ex:                                  # noqa: BLE001
            print(f"  Argoverse validation cache not available ({ex}); skipping real-scene latency")
            val = None
        if val is not None:
            for pname, dt in precisions:
                pre, gpu, e2e, na, nl = [], [], [], [], []
                for i in range(len(val)):
                    t0 = time.perf_counter()
                    item = val[i]
                    batch = collate_fn([item])
                    t1 = time.perf_counter()
                    batch = to_device(batch, device)
                    with Timer(device) as tm:
                        out = forward(model, batch, device, dt)
                    _ = out["traj"].float().cpu()
                    sync(device)
                    if i >= args.warmup:
                        pre.append((t1 - t0) * 1e3)
                        gpu.append(tm.ms)
                        e2e.append((time.perf_counter() - t0) * 1e3)
                        na.append(int(item["agent_masks"].sum()))
                        nl.append(int(item["lane_segs"].shape[0]))
                g, e, p = stats(gpu), stats(e2e), stats(pre)
                rows.append({"case": f"Argoverse validation ({len(gpu)} scenes; mean {np.mean(na):.1f} agents, "
                                     f"{np.mean(nl):.1f} lanes)", "precision": pname, "batch": 1,
                             **{"gpu_" + k: v for k, v in g.items()}, **{"e2e_" + k: v for k, v in e.items()},
                             "cpu_preprocess_mean_ms": p["mean_ms"], "scenes_per_s": 1e3 / e["mean_ms"]})
                print(f"  [{pname:>14}] Argoverse val scenes, batch 1: GPU {g['mean_ms']:.2f} ms (p95 {g['p95_ms']:.2f}), "
                      f"end-to-end {e['mean_ms']:.2f} ms incl. {p['mean_ms']:.2f} ms CPU preprocessing "
                      f"({np.mean(na):.1f} agents, {np.mean(nl):.1f} lanes on average)")

    # ---- D: real-world deployment
    if args.csv:
        xy, valid, cls, tids = load_log(args.csv)
        for pname, dt in precisions:
            df = run_realworld(model, ds, xy, valid, device, dt, obs, pred, MA, args.rw_stride)
            df.insert(0, "precision", pname)
            df.to_csv(os.path.join(args.out_dir, f"latency_realworld_frames_{pname}.csv"), index=False)
            s = {c: stats(df[c]) for c in ("total_ms", "forward_gpu_ms", "build_ms", "preprocess_ms", "h2d_ms", "d2h_ms",
                                           "to_world_ms")}
            busy = df[df.road_users >= df.road_users.quantile(0.9)]
            rows.append({"case": f"real-world log, all road users per frame ({len(df)} frames, mean "
                                 f"{df.road_users.mean():.1f}, max {df.road_users.max()} road users)",
                         "precision": pname, "batch": "per frame",
                         **{"gpu_" + k: v for k, v in s["forward_gpu_ms"].items()},
                         **{"e2e_" + k: v for k, v in s["total_ms"].items()},
                         "frames_per_s": 1e3 / s["total_ms"]["mean_ms"],
                         "busiest10pct_total_mean_ms": busy.total_ms.mean(),
                         "busiest10pct_road_users": busy.road_users.mean()})
            print(f"  [{pname:>14}] real-world log, {len(df)} frames, {df.road_users.mean():.1f} road users per frame "
                  f"(max {df.road_users.max()}): total {s['total_ms']['mean_ms']:.2f} ms per frame "
                  f"(p95 {s['total_ms']['p95_ms']:.2f}, {1e3 / s['total_ms']['mean_ms']:.1f} frames/s); "
                  f"forward {s['forward_gpu_ms']['mean_ms']:.2f} ms, scene building {s['build_ms']['mean_ms']:.2f} ms, "
                  f"preprocessing {s['preprocess_ms']['mean_ms']:.2f} ms; busiest 10 % of frames "
                  f"({busy.road_users.mean():.1f} road users): {busy.total_ms.mean():.2f} ms")
            report["realworld_" + pname] = {k: v for k, v in s.items()}

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out_dir, "latency_summary.csv"), index=False)
    report["summary"] = rows
    json.dump(report, open(os.path.join(args.out_dir, "latency_report.json"), "w"), indent=1, default=float)
    print(f"\nsaved {args.out_dir}/latency_summary.csv, latency_report.json and the per-frame CSVs")


if __name__ == "__main__":
    main()
