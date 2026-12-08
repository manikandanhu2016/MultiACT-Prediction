"""
MultiACT - Argoverse 1.1 scene builder.

Turns one Argoverse 1.1 forecasting CSV (+ the HD map) into a fixed-size,
frame-independent "raw scene" made of numpy arrays. Both the preprocessing
cache and the on-the-fly CSV backend use this single function, so cached and
uncached training see identical data.

Raw scene contents (all positions in metres, relative to the focal AGENT's
position at the last observed frame t = obs_len-1; world = rel + origin):
    agents_xy     [MA, T, 2] float32   T = obs_len + pred_len (50)
    agents_valid  [MA, T]    bool      per-frame observation flag
    agents_type   [MA]       int8      0 AGENT, 1 AV, 2 OTHERS, -1 padding
    num_agents    int                  slot 0 is always the focal AGENT
    lanes_xy      [ML, P, 2] float16   lane centerlines resampled to P points
    lanes_flags   [ML, 4]    int8      is_intersection, turn LEFT, turn RIGHT,
                                       has_traffic_control
    num_lanes     int
    origin        [2] float64          focal position (world) at t = obs_len-1
    city_id       int                  0 MIA, 1 PIT
    seq_id        int                  numeric CSV file name (leaderboard key)
    has_future    bool                 False for the test split

Notes
-----
* Neighbours are the agents nearest to the focal agent at the current frame; they only need to
  be observed at that frame (missing history frames are zero with a validity flag of 0).
* Argoverse 1 object types are AGENT / AV / OTHERS (no vehicle, pedestrian or bicycle classes).
* Lanes are ranked by distance before truncation and keep their semantics
  (turn direction, intersection, traffic control).
* Test CSVs (20 frames, no future) are supported.
"""

import os

import numpy as np
import pandas as pd

OBJECT_TYPES = {"AGENT": 0, "AV": 1, "OTHERS": 2}
TYPE_NAMES = ["AGENT", "AV", "OTHERS"]
CITY_IDS = {"MIA": 0, "PIT": 1}
CITY_NAMES = ["MIA", "PIT"]
NUM_LANE_FLAGS = 4


def resample_polyline(points, num_points):
    """Resample a polyline [N,2] to num_points equally spaced by arc length."""
    points = np.asarray(points, dtype=np.float64)[:, :2]
    if len(points) == 1:
        return np.repeat(points, num_points, axis=0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 1e-6:
        return np.repeat(points[:1], num_points, axis=0)
    target = np.linspace(0.0, cum[-1], num_points)
    x = np.interp(target, cum, points[:, 0])
    y = np.interp(target, cum, points[:, 1])
    return np.stack([x, y], axis=-1)


def empty_scene(max_agents, total_len, max_lanes, lane_points):
    return {
        "agents_xy": np.zeros((max_agents, total_len, 2), np.float32),
        "agents_valid": np.zeros((max_agents, total_len), bool),
        "agents_type": np.full((max_agents,), -1, np.int8),
        "num_agents": 0,
        "lanes_xy": np.zeros((max_lanes, lane_points, 2), np.float16),
        "lanes_flags": np.zeros((max_lanes, NUM_LANE_FLAGS), np.int8),
        "num_lanes": 0,
        "origin": np.zeros(2, np.float64),
        "city_id": 0,
        "seq_id": -1,
        "has_future": False,
    }


def query_lanes(avm, city, origin, radius, max_lanes, lane_points):
    """Nearest `max_lanes` lane centerlines (relative to origin) + semantics."""
    xy = np.zeros((max_lanes, lane_points, 2), np.float16)
    flags = np.zeros((max_lanes, NUM_LANE_FLAGS), np.int8)
    if avm is None:
        return xy, flags, 0
    lane_ids = avm.get_lane_ids_in_xy_bbox(float(origin[0]), float(origin[1]), city, float(radius))
    lane_dict = avm.city_lane_centerlines_dict[city]
    candidates = []
    for lid in lane_ids:
        lane = lane_dict.get(lid) if hasattr(lane_dict, "get") else lane_dict[lid]
        if lane is None:
            continue
        cl = np.asarray(lane.centerline, dtype=np.float64)[:, :2]
        if len(cl) < 2:
            continue
        dist = float(np.min(np.linalg.norm(cl - origin[None], axis=1)))
        candidates.append((dist, lid, cl, lane))
    candidates.sort(key=lambda c: (c[0], c[1]))
    candidates = candidates[:max_lanes]
    for i, (_, _, cl, lane) in enumerate(candidates):
        xy[i] = (resample_polyline(cl, lane_points) - origin[None]).astype(np.float16)
        turn = str(getattr(lane, "turn_direction", "NONE")).upper()
        flags[i] = [
            int(bool(getattr(lane, "is_intersection", False))),
            int(turn == "LEFT"),
            int(turn == "RIGHT"),
            int(bool(getattr(lane, "has_traffic_control", False))),
        ]
    return xy, flags, len(candidates)


def build_scene_from_csv(path, avm, obs_len=20, pred_len=30, max_agents=32,
                         lane_radius=100.0, max_lanes=160, lane_points=10):
    """Build the raw scene dictionary for one forecasting CSV file."""
    total_len = obs_len + pred_len
    scene = empty_scene(max_agents, total_len, max_lanes, lane_points)
    df = pd.read_csv(path, dtype={"TRACK_ID": str, "OBJECT_TYPE": str, "CITY_NAME": str})
    scene["seq_id"] = int(os.path.splitext(os.path.basename(path))[0])
    city = str(df["CITY_NAME"].iloc[0])
    scene["city_id"] = CITY_IDS.get(city, 0)

    times = np.sort(df["TIMESTAMP"].unique())
    if len(times) < obs_len:
        raise ValueError(f"{path}: only {len(times)} timestamps (< obs_len={obs_len})")
    has_future = len(times) >= total_len
    times = times[:total_len] if has_future else times[:obs_len]
    scene["has_future"] = bool(has_future)
    cur = obs_len - 1

    df = df[df["TIMESTAMP"].isin(times)]
    frame_idx = np.searchsorted(times, df["TIMESTAMP"].to_numpy())

    focal_ids = df.loc[df["OBJECT_TYPE"].str.upper() == "AGENT", "TRACK_ID"].unique()
    if len(focal_ids) != 1:
        raise ValueError(f"{path}: expected exactly one AGENT track, found {len(focal_ids)}")
    focal_id = focal_ids[0]

    tracks = []
    xs, ys = df["X"].to_numpy(np.float64), df["Y"].to_numpy(np.float64)
    tids, otypes = df["TRACK_ID"].to_numpy(), df["OBJECT_TYPE"].str.upper().to_numpy()
    order = np.argsort(tids, kind="stable")
    tids_s = tids[order]
    bounds = np.flatnonzero(np.r_[True, tids_s[1:] != tids_s[:-1], True])
    for s, e in zip(bounds[:-1], bounds[1:]):
        rows = order[s:e]
        tid = tids_s[s]
        xy = np.zeros((total_len, 2), np.float64)
        valid = np.zeros(total_len, bool)
        for r in rows[::-1]:  # reversed so the first occurrence of a duplicate frame wins
            f = frame_idx[r]
            xy[f] = (xs[r], ys[r])
            valid[f] = True
        if not valid[cur]:
            continue  # must be observed at the current frame to be predicted/used
        typ = "AGENT" if tid == focal_id else ("AV" if otypes[rows[0]] == "AV" else "OTHERS")
        tracks.append((tid, typ, xy, valid))

    focal = [t for t in tracks if t[0] == focal_id]
    if not focal:
        raise ValueError(f"{path}: focal AGENT not observed at frame {cur}")
    origin = focal[0][2][cur].copy()
    others = [t for t in tracks if t[0] != focal_id]
    others.sort(key=lambda t: (float(np.linalg.norm(t[2][cur] - origin)), str(t[0])))
    tracks = (focal + others)[:max_agents]

    for i, (_, typ, xy, valid) in enumerate(tracks):
        rel = np.where(valid[:, None], xy - origin[None], 0.0)
        scene["agents_xy"][i] = rel.astype(np.float32)
        scene["agents_valid"][i] = valid
        scene["agents_type"][i] = OBJECT_TYPES[typ]
    scene["num_agents"] = len(tracks)
    scene["origin"] = origin

    lx, lf, nl = query_lanes(avm, city, origin, lane_radius, max_lanes, lane_points)
    scene["lanes_xy"], scene["lanes_flags"], scene["num_lanes"] = lx, lf, nl
    return scene
