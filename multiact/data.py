"""
MultiACT - PyTorch dataset and collate function (Argoverse 1.1).

Two backends (cfg.data.backend):
  * "cache" (default, fast): reads the memory-mapped arrays written by
    preprocess.py. No pandas / map queries during training.
  * "csv": builds every scene on the fly from the raw CSV + HD map (slow;
    useful for debugging or if you have not preprocessed yet).

Both backends produce the same raw scene (multiact/scene.py); this file
then applies the focal-agent coordinate frame:
  origin  = focal AGENT position at the last observed frame
  heading = focal displacement over the last 0.5 s (falls back to longer
            baselines for slow agents)
  scale   = cfg.data.coordinate_scale (metres per normalized unit)

Model inputs (all in the shared focal frame, divided by scale):
  past_trajs  [A, 20, 5]  x, y (normalized), dx, dy (metres/step), valid
  lane_segs   [L, P-1, 11] per lane polyline: start xy, end xy, unit
              direction, length (units of 10 m), is_intersection, turn_left, turn_right,
              has_traffic_control
  fut_trajs   [A, 30, 2]  supervision target (zeros on the test split)
  agent_masks / target_masks / agent_types / lane_masks
"""

import glob
import json
import math
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from multiact.scene import CITY_NAMES, NUM_LANE_FLAGS, build_scene_from_csv

PAD_TYPE = 3  # agent type id used for empty slots (AGENT=0, AV=1, OTHERS=2)
CACHE_ARRAYS = ["agents_xy", "agents_valid", "agents_type", "num_agents", "lanes_xy",
                "lanes_flags", "num_lanes", "origin", "city_id", "seq_id", "has_future"]
LANE_FEATURE_DIM = 7 + NUM_LANE_FLAGS  # 11
AGENT_FEATURE_DIM = 5


def split_dir_name(cfg, split):
    keys = {"train": "split_train", "val": "split_val", "test": "split_test"}
    if split not in keys:
        raise ValueError(f"Unsupported split {split!r}; expected train/val/test")
    return cfg.data[keys[split]]


def cache_dir_for(cfg, split):
    root = cfg.data.get("cache_root") or os.path.join(cfg.data["root"], "multiact_cache")
    return os.path.join(os.path.expanduser(root), split_dir_name(cfg, split))


def focal_heading(xy, valid, cur):
    """Robust heading (cos, sin) of the focal agent from its observed history."""
    last = xy[cur]
    for back, min_dist in ((5, 0.5), (10, 0.5), (cur, 0.3)):
        j = cur - back
        if j >= 0 and valid[j]:
            d = last - xy[j]
            n = float(np.hypot(d[0], d[1]))
            if n > min_dist:
                return d[0] / n, d[1] / n
    return 1.0, 0.0


class ArgoverseDataset(Dataset):
    """Argoverse 1.1 multi-agent dataset with a shared focal-agent frame."""

    def __init__(self, cfg, split="train", subset_fraction=1.0, max_scenes=None, subset_seed=0):
        super().__init__()
        d = cfg.data
        self.cfg, self.split = cfg, split
        self.obs_len, self.pred_len = int(d["obs_len"]), int(d["pred_len"])
        self.max_agents = int(d["max_agents"])
        self.max_lanes = int(d["max_lanes"])
        self.lane_points = int(d.get("lane_points", 10))
        self.lane_radius = float(d.get("lane_radius", 100.0))
        self.scale = float(d.get("coordinate_scale", 50.0))
        self.backend = str(d.get("backend", "cache")).lower()
        self._mm = None
        self.avm = None

        if self.backend == "cache":
            self.cache_dir = cache_dir_for(cfg, split)
            meta_path = os.path.join(self.cache_dir, "meta.json")
            if not os.path.isfile(meta_path):
                raise FileNotFoundError(
                    f"No preprocessed cache at {self.cache_dir}. Run preprocess.py "
                    f"--split {split} first, or set data.backend=csv.")
            with open(meta_path) as f:
                self.meta = json.load(f)
            if not self.meta.get("complete", False):
                raise RuntimeError(f"Cache {self.cache_dir} is incomplete; re-run preprocessing.")
            for key, need in (("max_agents", self.max_agents), ("max_lanes", self.max_lanes)):
                if self.meta[key] < need:
                    raise ValueError(f"Cache {key}={self.meta[key]} < config {key}={need}; re-run preprocessing.")
            if self.meta["lane_points"] != self.lane_points:
                raise ValueError("Cache lane_points differs from config; re-run preprocessing.")
            n_total = int(self.meta["count"])
        else:
            self.files = sorted(glob.glob(os.path.join(d["root"], split_dir_name(cfg, split), "*.csv")))
            if not self.files:
                raise FileNotFoundError(f"No CSV files for split {split!r} under {d['root']}")
            from multiact.utils import get_avm
            self.avm = get_avm(d["root"])
            n_total = len(self.files)

        idx = np.arange(n_total)
        if subset_fraction < 1.0 or max_scenes is not None:
            rng = np.random.RandomState(subset_seed)
            idx = rng.permutation(n_total)
            n = int(round(n_total * float(subset_fraction)))
            if max_scenes is not None:
                n = min(n, int(max_scenes))
            idx = np.sort(idx[:max(1, n)])
        self.indices = idx

    def __len__(self):
        return len(self.indices)

    # ------------------------------------------------------------------ raw
    def _open_cache(self):
        self._mm = {k: np.load(os.path.join(self.cache_dir, k + ".npy"), mmap_mode="r")
                    for k in CACHE_ARRAYS}

    def _raw_scene(self, i):
        if self.backend == "cache":
            if self._mm is None:
                self._open_cache()
            m = self._mm
            return {
                "agents_xy": np.array(m["agents_xy"][i, :self.max_agents], np.float32),
                "agents_valid": np.array(m["agents_valid"][i, :self.max_agents]),
                "agents_type": np.array(m["agents_type"][i, :self.max_agents]),
                "num_agents": min(int(m["num_agents"][i]), self.max_agents),
                "lanes_xy": np.array(m["lanes_xy"][i, :self.max_lanes], np.float32),
                "lanes_flags": np.array(m["lanes_flags"][i, :self.max_lanes]),
                "num_lanes": min(int(m["num_lanes"][i]), self.max_lanes),
                "origin": np.array(m["origin"][i], np.float64),
                "city_id": int(m["city_id"][i]),
                "seq_id": int(m["seq_id"][i]),
                "has_future": bool(m["has_future"][i]),
            }
        s = build_scene_from_csv(self.files[i], self.avm, self.obs_len, self.pred_len,
                                 self.max_agents, self.lane_radius, self.max_lanes, self.lane_points)
        s["lanes_xy"] = s["lanes_xy"].astype(np.float32)
        return s

    # ------------------------------------------------------------ transform
    def _transform(self, s):
        cur = self.obs_len - 1
        MA, To = self.max_agents, self.obs_len
        na = s["num_agents"]
        xy, valid = s["agents_xy"], s["agents_valid"]
        c, sn = focal_heading(xy[0], valid[0], cur)
        sc = self.scale

        def rot(p):  # world-aligned relative metres -> focal frame, normalized
            return np.stack((p[..., 0] * c + p[..., 1] * sn,
                             -p[..., 0] * sn + p[..., 1] * c), axis=-1) / sc

        local = rot(xy) * valid[..., None]
        past, fut = local[:, :To], local[:, To:]
        pv = valid[:, :To]
        delta = np.zeros_like(past)
        step_ok = pv[:, 1:] & pv[:, :-1]
        # displacement channels in METRES per 0.1 s step (positions stay normalized);
        # dividing velocities by the 50 m scale made them ~0.02 and nearly invisible
        delta[:, 1:] = (past[:, 1:] - past[:, :-1]) * step_ok[..., None] * sc
        past_feat = np.concatenate([past, delta, pv[..., None].astype(np.float32)], axis=-1)

        agent_masks = np.zeros(MA, bool)
        agent_masks[:na] = True
        if s["has_future"]:
            target_masks = agent_masks & valid[:, To:].all(axis=1)
        else:
            target_masks = np.zeros(MA, bool)
            target_masks[0] = True  # focal prediction requested; no ground truth
        types = s["agents_type"].astype(np.int64)
        types[na:] = PAD_TYPE
        types[types < 0] = PAD_TYPE

        nl = s["num_lanes"]
        lanes = rot(s["lanes_xy"][:nl])                            # [nl, P, 2]
        start, end = lanes[:, :-1], lanes[:, 1:]
        vec = end - start
        length = np.linalg.norm(vec, axis=-1, keepdims=True)
        direction = vec / np.maximum(length, 1e-6)
        flags = np.repeat(s["lanes_flags"][:nl, None, :].astype(np.float32), lanes.shape[1] - 1, axis=1)
        lane_feat = np.concatenate([start, end, direction, length * sc / 10.0, flags], axis=-1).astype(np.float32)

        return {
            "past_trajs": torch.from_numpy(past_feat.astype(np.float32)),
            "fut_trajs": torch.from_numpy(fut.astype(np.float32)),
            "agent_masks": torch.from_numpy(agent_masks),
            "target_masks": torch.from_numpy(target_masks),
            "agent_types": torch.from_numpy(types),
            "lane_segs": torch.from_numpy(lane_feat),
            "norm_params": {"ref_pos": s["origin"].astype(float), "scale": sc,
                            "cos": float(c), "sin": float(sn), "frame": "focal_heading"},
            "CITY_NAME": CITY_NAMES[s["city_id"]],
            "seq_id": s["seq_id"],
            "has_future": s["has_future"],
        }

    def __getitem__(self, idx):
        i = int(self.indices[idx])
        try:
            return self._transform(self._raw_scene(i))
        except Exception as e:
            where = self.files[i] if self.backend == "csv" else f"cache index {i}"
            raise RuntimeError(f"Failed to build scene {where}: {e}") from e


def collate_fn(batch):
    """Stack fixed-size tensors and pad the variable number of lane polylines."""
    out = {k: torch.stack([b[k] for b in batch], 0)
           for k in ("past_trajs", "fut_trajs", "agent_masks", "target_masks", "agent_types")}
    max_nl = max(1, max(b["lane_segs"].shape[0] for b in batch))
    ref = batch[0]["lane_segs"]
    P1 = ref.shape[1] if ref.dim() == 3 and ref.shape[0] > 0 else 9
    lanes = torch.zeros(len(batch), max_nl, P1, LANE_FEATURE_DIM)
    lane_masks = torch.zeros(len(batch), max_nl, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["lane_segs"].shape[0]
        if n:
            lanes[i, :n] = b["lane_segs"]
            lane_masks[i, :n] = True
    out["lane_segs"], out["lane_masks"] = lanes, lane_masks
    out["scale"] = torch.tensor([b["norm_params"]["scale"] for b in batch], dtype=torch.float32)
    out["norm_params"] = [b["norm_params"] for b in batch]
    out["CITY_NAME"] = [b["CITY_NAME"] for b in batch]
    out["seq_id"] = [b["seq_id"] for b in batch]
    out["has_future"] = torch.tensor([b["has_future"] for b in batch], dtype=torch.bool)
    return out


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}


def local_to_world(x, norm_params):
    """Inverse of the focal-frame transform for one scene (numpy or torch, [...,2])."""
    sc, c, sn = norm_params["scale"], norm_params["cos"], norm_params["sin"]
    ref = norm_params["ref_pos"]
    if isinstance(x, torch.Tensor):
        x = x.detach().double().cpu().numpy()
    x = np.asarray(x, np.float64) * sc
    wx = x[..., 0] * c - x[..., 1] * sn + ref[0]
    wy = x[..., 0] * sn + x[..., 1] * c + ref[1]
    return np.stack([wx, wy], axis=-1)
