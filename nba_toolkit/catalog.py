"""Introspective catalog of every nba_api endpoint (stats + live).

Nothing is hard-coded: endpoints, their parameters, defaults, required
arguments, valid parameter values and expected datasets/columns are discovered
from the installed nba_api package, so upgrades to nba_api are picked up
automatically.
"""

from __future__ import annotations

import difflib
import importlib
import inspect
from dataclasses import dataclass, field
from functools import lru_cache

from nba_api.stats.library import parameters as _params_mod

_SKIP = {"self", "proxy", "headers", "timeout", "get_request"}


@dataclass
class ParamInfo:
    name: str
    default: object
    required: bool
    choices: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"name": self.name, "default": self.default, "required": self.required, "choices": self.choices}


@dataclass
class EndpointInfo:
    name: str  # canonical lowercase name, live ones prefixed with "live."
    class_name: str
    kind: str  # "stats" | "live"
    cls: type
    params: list[ParamInfo]
    datasets: dict[str, list[str]]  # expected dataset -> columns (stats only)
    url_template: str

    @property
    def required(self) -> list[str]:
        return [p.name for p in self.params if p.required]

    def param(self, name: str) -> ParamInfo | None:
        return next((p for p in self.params if p.name == name), None)


@lru_cache(maxsize=1)
def _param_classes() -> dict[str, type]:
    return {
        name.lower(): obj
        for name, obj in inspect.getmembers(_params_mod, inspect.isclass)
        if obj.__module__ == _params_mod.__name__
    }


def param_choices(param_name: str) -> list[str]:
    """Known allowed values for a parameter (e.g. per_mode_detailed -> Totals, PerGame...)."""
    cls = _param_classes().get(param_name.replace("_", "").lower())
    if cls is None:
        return []
    values = []
    for attr, val in vars(cls).items():
        if attr.startswith("_") or attr == "default" or callable(val) or isinstance(val, (classmethod, staticmethod)):
            continue
        if isinstance(val, (str, int)) and str(val) not in values:
            values.append(str(val))
    return values


def _build_params(cls) -> list[ParamInfo]:
    out = []
    for name, p in inspect.signature(cls.__init__).parameters.items():
        if name in _SKIP or p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            continue
        required = p.default is inspect.Parameter.empty
        out.append(ParamInfo(name, None if required else p.default, required, param_choices(name)))
    return out


@lru_cache(maxsize=1)
def stats_endpoints() -> dict[str, EndpointInfo]:
    from nba_api.stats import endpoints as pkg

    found: dict[str, EndpointInfo] = {}
    for mod_name in sorted(pkg.__all__):
        try:
            mod = importlib.import_module(f"nba_api.stats.endpoints.{mod_name}")
        except Exception:
            continue
        cls = next(
            (c for n, c in inspect.getmembers(mod, inspect.isclass) if n.lower() == mod_name.lower()),
            None,
        )
        if cls is None or not hasattr(cls, "endpoint"):
            continue
        found[mod_name.lower()] = EndpointInfo(
            name=mod_name.lower(),
            class_name=cls.__name__,
            kind="stats",
            cls=cls,
            params=_build_params(cls),
            datasets=dict(getattr(cls, "expected_data", {}) or {}),
            url_template=f"https://stats.nba.com/stats/{cls.endpoint}",
        )
    return found


@lru_cache(maxsize=1)
def live_endpoints() -> dict[str, EndpointInfo]:
    from nba_api.live.nba import endpoints as pkg

    found: dict[str, EndpointInfo] = {}
    for mod_name in sorted(pkg.__all__):
        mod = importlib.import_module(f"nba_api.live.nba.endpoints.{mod_name}")
        cls = next(
            (c for n, c in inspect.getmembers(mod, inspect.isclass) if n.lower() == mod_name.lower()),
            None,
        )
        if cls is None:
            continue
        found[f"live.{mod_name.lower()}"] = EndpointInfo(
            name=f"live.{mod_name.lower()}",
            class_name=cls.__name__,
            kind="live",
            cls=cls,
            params=_build_params(cls),
            datasets={},
            url_template="https://cdn.nba.com/static/json/liveData/" + getattr(cls, "endpoint_url", ""),
        )
    return found


def all_endpoints() -> dict[str, EndpointInfo]:
    return {**stats_endpoints(), **live_endpoints()}


def get_endpoint(name: str) -> EndpointInfo:
    """Resolve 'LeagueDashPlayerStats', 'leaguedashplayerstats', 'live.boxscore', 'live:BoxScore'..."""
    key = name.strip().lower().replace(":", ".").replace("-", "").replace("_", "")
    eps = all_endpoints()
    if key in eps:
        return eps[key]
    if f"live.{key}" in eps and key not in stats_endpoints():
        return eps[f"live.{key}"]
    suggestions = difflib.get_close_matches(key, list(eps), n=5, cutoff=0.5)
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise KeyError(f"Unknown endpoint {name!r}.{hint} (see NBAClient.endpoints())")
