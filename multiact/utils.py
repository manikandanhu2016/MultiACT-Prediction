"""MultiACT - shared helpers: seeding, Argoverse map loading and model loading."""

import os
import random

import numpy as np
import torch

from multiact.config import Cfg
from multiact.model import MultiACT


def seed_everything(seed: int, deterministic: bool = True):
    """Seed Python, NumPy and PyTorch random generators."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_avm(data_root):
    """Load ArgoverseMap from ``<data_root>/map_files`` (``data_root`` may also be map_files itself)."""
    try:
        from argoverse.map_representation.map_api import ArgoverseMap
    except ImportError as exc:
        raise ImportError("Could not import ArgoverseMap. Install argoverse-api (see README).") from exc
    data_root = os.path.abspath(os.path.expanduser(os.fspath(data_root)))
    map_dir = data_root if os.path.basename(data_root) == "map_files" else os.path.join(data_root, "map_files")
    if not os.path.isdir(map_dir):
        raise FileNotFoundError(f"Argoverse map directory not found: {map_dir}")
    # argoverse-api versions differ in their constructor argument
    for kwargs in ({"root": map_dir}, {"map_dir": map_dir}):
        try:
            return ArgoverseMap(**kwargs)
        except TypeError:
            pass
    return ArgoverseMap(map_dir)


def load_model(cfg, ckpt_path, device, raw_weights=False):
    """Build MultiACT and load a checkpoint.

    The model, loss and data-geometry settings stored in the checkpoint take precedence over
    ``cfg`` (so a checkpoint always rebuilds the model it was trained as); data paths and all
    other settings come from ``cfg``. Uses the EMA weights when the checkpoint has them, unless
    ``raw_weights``. Returns (model in eval mode, merged config)."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = cfg
    if isinstance(ck, dict) and ck.get("config"):
        saved = Cfg(ck["config"])
        mcfg = cfg.copy()
        for key in ("model", "loss"):
            if key in saved:
                mcfg[key] = saved[key]
        mcfg["data"] = Cfg({**cfg.data, **{k: saved.data[k] for k in ("coordinate_scale", "obs_len", "pred_len")
                                          if k in saved.get("data", {})}})
    model = MultiACT(mcfg).to(device)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        use_ema = not raw_weights and ck.get("ema_model_state_dict")
        state = ck["ema_model_state_dict"] if use_ema else ck["model_state_dict"]
        print(f"Loaded {'EMA' if use_ema else 'model'} weights from {ckpt_path} (epoch {ck.get('epoch')})")
    else:
        state = ck
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, mcfg
