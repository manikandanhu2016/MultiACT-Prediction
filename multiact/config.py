"""
MultiACT - configuration.

Attribute-access configuration dictionary plus YAML loading and command-line
overrides.

    cfg = load_config("configs/multiact.yaml", overrides=["train.lr=5e-4"])
    cfg.train.lr            # attribute access
    cfg["train"]["lr"]      # dictionary access

Overrides use dotted keys; values are parsed with YAML so that numbers,
booleans and lists keep their types (e.g. "train.epochs=10").
"""

from collections.abc import Mapping

import yaml


class Cfg(dict):
    """Dictionary with safe attribute-style access (nested mappings converted)."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.update(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"Cfg has no configuration key {name!r}") from exc

    def __setattr__(self, name, value):
        self[name] = to_cfg(value)

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(f"Cfg has no configuration key {name!r}") from exc

    def __setitem__(self, key, value):
        super().__setitem__(key, to_cfg(value))

    def update(self, *args, **kwargs):
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        incoming = dict(args[0]) if args else {}
        incoming.update(kwargs)
        for key, value in incoming.items():
            super().__setitem__(key, to_cfg(value))

    def copy(self):
        return Cfg(self)

    def to_dict(self):
        def conv(v):
            if isinstance(v, Mapping):
                return {k: conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v
        return conv(self)


def to_cfg(value):
    """Recursively convert mappings to Cfg, including mappings in lists."""
    if isinstance(value, Cfg):
        return value
    if isinstance(value, Mapping):
        return Cfg(value)
    if isinstance(value, list):
        return [to_cfg(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_cfg(item) for item in value)
    return value


def cfg_from_dict(mapping):
    if not isinstance(mapping, Mapping):
        raise TypeError(f"Expected a mapping for configuration, got {type(mapping).__name__}")
    return Cfg(mapping)


def apply_overrides(cfg, overrides):
    """Apply ["a.b.c=value", ...] overrides in place. Unknown keys are created."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must look like key.sub=value")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = cfg
        parts = key.strip().split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], Mapping):
                node[part] = Cfg()
            node = node[part]
        node[parts[-1]] = value
    return cfg


def load_config(path, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = Cfg(yaml.safe_load(f))
    return apply_overrides(cfg, overrides)
