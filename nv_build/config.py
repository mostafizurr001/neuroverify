"""
config.py -- NeuroVerify v4.0
Central config loader.  All Python modules import this; nothing is hardcoded.

Usage
-----
    from config import get_config
    cfg = get_config()
    cfg.version                        # "4.0.0"
    cfg.erp.n400.weight               # 0.40
    cfg.get("erp.n400.weight", 0.4)   # dot-string access with default
    cfg["sensitivity"]["balanced"]["threshold"]  # dict access
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import yaml


# -----------------------------------------------------------------------------
# Dot-notation dict wrapper
# -----------------------------------------------------------------------------

class _D:
    """
    Recursive wrapper around a plain dict that adds attribute (dot) access.
    Both ``obj.key`` and ``obj['key']`` work.  Nested dicts are wrapped lazily.
    """

    __slots__ = ("_d",)

    def __init__(self, data: dict) -> None:
        object.__setattr__(self, "_d", data)

    # -- attribute access ------------------------------------------------------
    def __getattr__(self, key: str) -> Any:
        d = object.__getattribute__(self, "_d")
        if key not in d:
            raise AttributeError(f"Config key '{key}' not found")
        v = d[key]
        return _D(v) if isinstance(v, dict) else v

    def __setattr__(self, key: str, val: Any) -> None:
        object.__getattribute__(self, "_d")[key] = val

    # -- dict-style access -----------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        v = object.__getattribute__(self, "_d")[key]
        return _D(v) if isinstance(v, dict) else v

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_d")

    def __iter__(self) -> Iterator:
        return iter(object.__getattribute__(self, "_d"))

    def __len__(self) -> int:
        return len(object.__getattribute__(self, "_d"))

    # -- dotted key access with default ----------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        parts = dotted.split(".")
        node: Any = object.__getattribute__(self, "_d")
        for p in parts:
            if not isinstance(node, dict) or p not in node:
                return default
            node = node[p]
        return _D(node) if isinstance(node, dict) else node

    # -- plain dict extraction -------------------------------------------------
    def as_dict(self) -> dict:
        return object.__getattribute__(self, "_d")

    def keys(self):
        return object.__getattribute__(self, "_d").keys()

    def values(self):
        return object.__getattribute__(self, "_d").values()

    def items(self):
        return object.__getattribute__(self, "_d").items()

    def __repr__(self) -> str:
        return f"_D({object.__getattribute__(self, '_d')!r})"


# -----------------------------------------------------------------------------
# NeuroVerifyConfig
# -----------------------------------------------------------------------------

class NeuroVerifyConfig:
    """
    Loads config.yaml from *yaml_path* (defaults to same directory as this
    file) and exposes every value via dot-notation.

    JSON data files referenced in config are also loaded eagerly and exposed
    as ``cfg.markers``, ``cfg.stimuli``, ``cfg.knowledge_base``.
    """

    _DEFAULT_YAML = Path(__file__).parent / "config.yaml"

    def __init__(
        self,
        yaml_path: Optional[Union[str, Path]] = None,
        _data: Optional[dict] = None,
    ) -> None:
        if _data is not None:
            raw = _data
        else:
            p = Path(yaml_path) if yaml_path else self._DEFAULT_YAML
            with open(p, encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        self._root = _D(raw)
        self._raw  = raw

        # Load JSON data files referenced in config
        self._markers: dict  = self._load_json("data.markers") or {}
        self._stimuli:  list  = self._load_json("data.stimuli") or []
        self._kb:       list  = self._load_json("data.kb")      or []

    # -- transparent attribute delegation -------------------------------------
    def __getattr__(self, key: str) -> Any:
        if key.startswith("_"):
            raise AttributeError(key)
        return getattr(self._root, key)

    def __getitem__(self, key: str) -> Any:
        return self._root[key]

    def __contains__(self, key: str) -> bool:
        return key in self._root

    def get(self, dotted: str, default: Any = None) -> Any:
        return self._root.get(dotted, default)

    # -- typed shortcuts used by modules --------------------------------------

    @property
    def markers(self) -> dict:
        return self._markers

    @property
    def stimuli(self) -> list:
        return self._stimuli

    @property
    def knowledge_base(self) -> list:
        return self._kb

    def llm_priority(self) -> List[str]:
        return list(self._root.llm.priority)

    def provider(self, name: str) -> _D:
        return self._root.llm.providers[name]

    def sensitivity_threshold(self, level: str) -> float:
        return float(self._root["sensitivity"][level]["threshold"])

    def baseline_range(self, method: str, metric: str) -> tuple:
        return tuple(self._root["baselines"][method][metric])

    def domain_vocab(self) -> Dict[str, List[str]]:
        return {
            k: [str(w).replace("_", " ") for w in v]
            for k, v in self._root.graph.domain_vocab.items()
        }

    def relation_verbs(self) -> Dict[str, List[str]]:
        raw = self._root.graph.relation_verbs.as_dict()
        result = {}
        for group, words in raw.items():
            if isinstance(words, list):
                result[group] = [str(w) for w in words]
        return result

    def wiki_stopwords(self) -> List[str]:
        return [str(w) for w in self._root.wikipedia.stopwords]

    def as_dict(self) -> dict:
        return self._raw

    # -- internal helpers ------------------------------------------------------

    def _load_json(self, dotted_key: str) -> Any:
        rel = self._root.get(dotted_key)
        if not rel:
            return None
        path = Path(__file__).parent / str(rel)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[Config] Warning - could not load {path}: {exc}")
            return None

    def __repr__(self) -> str:
        return f"NeuroVerifyConfig(v{self._raw.get('version','?')})"


# -----------------------------------------------------------------------------
# Module-level singleton
# -----------------------------------------------------------------------------

_SINGLETON: Optional[NeuroVerifyConfig] = None


def get_config(yaml_path: Optional[str] = None) -> NeuroVerifyConfig:
    """Return the global singleton, creating it on first call."""
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = NeuroVerifyConfig(yaml_path=yaml_path)
    return _SINGLETON


def reload_config(yaml_path: Optional[str] = None) -> NeuroVerifyConfig:
    """Force reload -- useful during hot-reload development."""
    global _SINGLETON
    _SINGLETON = NeuroVerifyConfig(yaml_path=yaml_path)
    return _SINGLETON
