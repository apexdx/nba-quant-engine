"""High-level client: one generic call for every endpoint + convenience helpers."""

from __future__ import annotations

import difflib
import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from nba_api.library.http import NBAHTTP
from nba_api.live.nba.library.http import NBALiveHTTP
from nba_api.stats.endpoints._base import Endpoint as _StatsEndpoint
from nba_api.stats.library.http import NBAStatsHTTP
from nba_api.stats.static import players as _static_players
from nba_api.stats.static import teams as _static_teams

from . import catalog
from .cache import current_season_start_year
from .config import Config
from .errors import NBAToolkitError
from .transport import SmartSession

log = logging.getLogger("nba_toolkit")


def season_string(start_year: int) -> str:
    """2025 -> '2025-26'."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def normalize_season(val: str | int | None) -> str | None:
    """Normalize season input formats like '2025/2026', '2025-2026', '2025/26', or 2025 into canonical '2025-26'."""
    if val is None:
        return None
    s = str(val).strip()
    if s.isdigit() and len(s) == 4:
        y = int(s)
        return f"{y}-{str(y + 1)[-2:]}"
    m = re.match(r"^(\d{4})[/-](\d{4})$", s)
    if m:
        y1, y2 = m.groups()
        return f"{y1}-{y2[-2:]}"
    m = re.match(r"^(\d{4})/(\d{2})$", s)
    if m:
        y1, y2 = m.groups()
        return f"{y1}-{y2}"
    return s


def current_season() -> str:
    return season_string(current_season_start_year())


def previous_season() -> str:
    return season_string(current_season_start_year() - 1)


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------
@dataclass
class EndpointResult:
    endpoint: str
    params: dict
    url: str
    datasets: dict[str, pd.DataFrame]
    raw: dict
    from_cache: bool = False
    stale: bool = False
    elapsed_s: float = 0.0
    extra: dict = field(default_factory=dict)

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.datasets[name]

    def __iter__(self):
        return iter(self.datasets.items())

    @property
    def names(self) -> list[str]:
        return list(self.datasets)

    def df(self, name: str | None = None) -> pd.DataFrame:
        """The named dataset, or the first one if no name is given."""
        if name is None:
            if not self.datasets:
                return pd.DataFrame()
            return next(iter(self.datasets.values()))
        return self.datasets[name]

    def summary(self) -> dict:
        return {
            "endpoint": self.endpoint,
            "from_cache": self.from_cache,
            "stale": self.stale,
            "elapsed_s": round(self.elapsed_s, 2),
            "datasets": {n: {"rows": len(d), "cols": d.shape[1]} for n, d in self.datasets.items()},
        }

    def save(self, directory: str | Path, fmt: str = "csv") -> list[Path]:
        """Write every dataset (csv/json/xlsx) plus the raw JSON payload."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        written = []
        stem = self.endpoint.replace(".", "_")
        for name, frame in self.datasets.items():
            if isinstance(frame.columns, pd.MultiIndex):
                frame = frame.copy()
                frame.columns = ["_".join(str(c) for c in col if str(c)) for col in frame.columns]
            path = out / f"{stem}__{name}.{fmt}"
            if fmt == "csv":
                frame.to_csv(path, index=False)
            elif fmt == "json":
                frame.to_json(path, orient="records", indent=1)
            elif fmt == "xlsx":
                frame.to_excel(path, index=False)
            else:
                raise ValueError("fmt must be csv, json or xlsx")
            written.append(path)
        raw_path = out / f"{stem}__raw.json"
        raw_path.write_text(json.dumps(self.raw, indent=1), encoding="utf-8")
        written.append(raw_path)
        return written


# --------------------------------------------------------------------------
# Live payload flatteners (nested JSON -> DataFrames)
# --------------------------------------------------------------------------
def _flatten_live(name: str, raw: dict) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if name == "live.scoreboard":
        sb = raw.get("scoreboard", {})
        games = sb.get("games", [])
        out["games"] = pd.json_normalize(games, sep="_")
        leaders = []
        for g in games:
            for side in ("homeLeaders", "awayLeaders"):
                row = (g.get("gameLeaders") or {}).get(side)
                if row:
                    leaders.append({"gameId": g["gameId"], "side": side[:4], **row})
        out["game_leaders"] = pd.DataFrame(leaders)
    elif name == "live.boxscore":
        game = raw.get("game", {})
        players, teams, periods = [], [], []
        for side in ("homeTeam", "awayTeam"):
            t = game.get(side, {})
            base = {"side": side[:4], "teamId": t.get("teamId"), "teamTricode": t.get("teamTricode")}
            for p in t.get("players", []):
                stats = p.get("statistics", {})
                info = {k: v for k, v in p.items() if k != "statistics"}
                players.append({**base, **info, **stats})
            teams.append({**base, "score": t.get("score"), **t.get("statistics", {})})
            for per in t.get("periods", []):
                periods.append({**base, **per})
        out["players"] = pd.DataFrame(players)
        out["teams"] = pd.DataFrame(teams)
        out["periods"] = pd.DataFrame(periods)
        out["officials"] = pd.DataFrame(game.get("officials", []))
        summary = {k: v for k, v in game.items() if k not in ("homeTeam", "awayTeam", "officials", "arena")}
        summary.update({f"arena_{k}": v for k, v in (game.get("arena") or {}).items()})
        out["game"] = pd.DataFrame([summary])
    elif name == "live.playbyplay":
        out["actions"] = pd.json_normalize(raw.get("game", {}).get("actions", []), sep="_")
    elif name == "live.odds":
        rows = []
        for g in raw.get("games", []):
            for m in g.get("markets", []):
                for b in m.get("books", []):
                    for o in b.get("outcomes", []):
                        rows.append({
                            "gameId": g.get("gameId"),
                            "homeTeamId": g.get("homeTeamId"),
                            "awayTeamId": g.get("awayTeamId"),
                            "market": m.get("name"),
                            "book": b.get("name"),
                            "bookCountry": b.get("countryCode"),
                            **o,
                        })
        out["odds"] = pd.DataFrame(rows)
        out["games"] = pd.json_normalize(
            [{k: v for k, v in g.items() if k != "markets"} for g in raw.get("games", [])], sep="_"
        )
    return out


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


# Explicit canonical aliases for external feeds (NBA schedule, Football.com/Sportradar, ESPN)
# mapped to official 3-letter NBA tricodes. Intentionally excludes loose nickname matching or
# ambiguous 2-letter words like "no" so non-NBA / exhibition teams still raise KeyError.
TEAM_NAME_ALIASES: dict[str, str] = {
    "la clippers": "LAC",
    "l a clippers": "LAC",
    "la lakers": "LAL",
    "l a lakers": "LAL",
    "ny knicks": "NYK",
    "n y knicks": "NYK",
    "gs warriors": "GSW",
    "g s warriors": "GSW",
    "sa spurs": "SAS",
    "s a spurs": "SAS",
    "no pelicans": "NOP",
    "n o pelicans": "NOP",
    "okc thunder": "OKC",
    "phila 76ers": "PHI",
    "philadelphia sixers": "PHI",
    "sixers": "PHI",
    "portland blazers": "POR",
    "blazers": "POR",
    "dallas mavs": "DAL",
    "mavs": "DAL",
    "cleveland cavs": "CLE",
    "cavs": "CLE",
    "minnesota wolves": "MIN",
    "wolves": "MIN",
    "wsh": "WAS",
    "pho": "PHX",
    "brk": "BKN",
    "cho": "CHA",
    "utah": "UTA",
    "gs": "GSW",
    "ny": "NYK",
    "sa": "SAS",
}


def _norm_team_key(s: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", _norm(s))
    return " ".join(cleaned.split())


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------
class NBAClient:
    """Rate-limited, cached, retrying access to every nba_api endpoint.

    >>> nba = NBAClient()
    >>> nba.get("leaguedashplayerstats", season="2025-26", per_mode_detailed="PerGame").df()
    >>> nba.player_game_log("LeBron James", season="2025-26")
    """

    BOX_SCORE_KINDS = {
        "traditional": "boxscoretraditionalv3",
        "advanced": "boxscoreadvancedv3",
        "misc": "boxscoremiscv3",
        "scoring": "boxscorescoringv3",
        "usage": "boxscoreusagev3",
        "fourfactors": "boxscorefourfactorsv3",
        "playertrack": "boxscoreplayertrackv3",
        "hustle": "boxscorehustlev2",
        "defensive": "boxscoredefensivev2",
        "matchups": "boxscorematchupsv3",
        "summary": "boxscoresummaryv3",
    }

    def __init__(self, config: Config | None = None, install: bool = True, **config_overrides):
        self.config = config or Config.from_env(**config_overrides)
        self.session = SmartSession(self.config)
        if install:
            self.install()

    # -- wiring ------------------------------------------------------------
    def install(self) -> None:
        """Route ALL nba_api traffic (even direct nba_api usage) through the smart session."""
        for cls in (NBAHTTP, NBAStatsHTTP, NBALiveHTTP):
            cls.set_session(self.session)

    def uninstall(self) -> None:
        for cls in (NBAHTTP, NBAStatsHTTP, NBALiveHTTP):
            cls._session = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self.uninstall()
        self.session.close()

    # -- discovery ---------------------------------------------------------
    @staticmethod
    def endpoints(kind: str = "all") -> list[str]:
        if kind == "stats":
            return sorted(catalog.stats_endpoints())
        if kind == "live":
            return sorted(catalog.live_endpoints())
        return sorted(catalog.all_endpoints())

    @staticmethod
    def describe(name: str) -> dict:
        info = catalog.get_endpoint(name)
        return {
            "name": info.name,
            "class": info.class_name,
            "kind": info.kind,
            "url": info.url_template,
            "required": info.required,
            "params": [p.as_dict() for p in info.params],
            "expected_datasets": info.datasets,
        }

    # -- the generic call ----------------------------------------------------
    def get(self, endpoint: str, **params: Any) -> EndpointResult:
        """Call ANY endpoint by name with its python keyword parameters."""
        info = catalog.get_endpoint(endpoint)
        valid = {p.name for p in info.params}
        unknown = set(params) - valid
        if unknown:
            hints = {u: difflib.get_close_matches(u, list(valid), n=3) for u in unknown}
            raise TypeError(f"{info.name}: unknown parameter(s) {hints}. Valid: {sorted(valid)}")
        missing = [r for r in info.required if r not in params]
        if missing:
            raise TypeError(f"{info.name}: missing required parameter(s) {missing}")

        # Normalize common season formats (e.g. '2025/2026', '2025-2026', 2025 -> '2025-26')
        for k in ("season", "season_nullable", "season_year"):
            if k in params and params[k] is not None:
                params[k] = normalize_season(params[k])

        # Intercept retired tracking endpoints so they succeed via active optical tracking
        if endpoint.lower() in ("playerdashptreb", "playerdashptpass"):
            from .tracking import handle_retired_tracking_endpoint
            return handle_retired_tracking_endpoint(self, endpoint.lower(), params)

        t0 = time.monotonic()
        ep = info.cls(**params, timeout=self.config.read_timeout)
        elapsed = time.monotonic() - t0
        last = self.session.metrics.last_request
        from_cache = last.get("source") == "cache"
        stale = bool(last.get("stale", False))
        raw = ep.get_dict()

        if info.kind == "stats":
            datasets = self._stats_frames(ep)
        else:
            datasets = _flatten_live(info.name, raw)
        try:
            url = ep.get_request_url() if info.kind == "stats" else ep.nba_response.get_url()
        except Exception:
            url = info.url_template
        return EndpointResult(info.name, params, url, datasets, raw, from_cache=from_cache, stale=stale, elapsed_s=elapsed)

    @staticmethod
    def _stats_frames(ep) -> dict[str, pd.DataFrame]:
        raw = ep.get_dict() if hasattr(ep, "get_dict") else {}
        sets = None
        # 1. If response has legacy resultSets / resultSet structure
        if "resultSets" in raw or "resultSet" in raw:
            try:
                sets = ep.nba_response.get_data_sets()
            except Exception:
                sets = None

        # 2. If modern v3 format or not yet resolved, use endpoint-specific parser
        if not sets and hasattr(ep, "endpoint"):
            try:
                sets = ep.nba_response.get_data_sets(ep.endpoint)
            except Exception:
                sets = None

        # 3. If sets were obtained, convert each to a DataFrame
        if sets:
            frames = {}
            for name, data in sets.items():
                try:
                    frames[name] = _StatsEndpoint.DataSet(data=data).get_data_frame()
                except Exception as e:
                    log.debug("could not frame %s.%s: %s", getattr(ep, "endpoint", "?"), name, e)
            if frames:
                return frames

        # 4. Fallback: use get_data_frames() and align with expected_data
        try:
            frames_list = ep.get_data_frames()
            exp_keys = list(getattr(ep, "expected_data", {}).keys())
            if frames_list:
                if len(frames_list) == len(exp_keys):
                    return dict(zip(exp_keys, frames_list))
                return {f"dataset_{i}": f for i, f in enumerate(frames_list)}
        except Exception as e:
            log.debug("fallback framing failed: %s", e)

        return {}

    def batch(self, calls: Iterable[tuple[str, dict]], skip_errors: bool = True, progress: bool = True):
        """Run many calls sequentially (rate limiting handles pacing).

        Returns a list of (endpoint, params, EndpointResult | Exception).
        Re-running after an interruption is cheap: finished calls come from cache.
        """
        calls = list(calls)
        results = []
        for i, (name, params) in enumerate(calls, 1):
            try:
                res = self.get(name, **params)
            except NBAToolkitError as e:
                if not skip_errors:
                    raise
                res = e
            results.append((name, params, res))
            if progress:
                tag = "ERR" if isinstance(res, Exception) else ("cache" if res.from_cache else "net")
                print(f"[{i}/{len(calls)}] {name} {tag}", flush=True)
        return results

    # -- lookups (offline, bundled with nba_api) -------------------------------
    @staticmethod
    def players(active_only: bool = False) -> pd.DataFrame:
        data = _static_players.get_active_players() if active_only else _static_players.get_players()
        return pd.DataFrame(data)

    @staticmethod
    def teams() -> pd.DataFrame:
        return pd.DataFrame(_static_teams.get_teams())

    @staticmethod
    def find_players(query: str, limit: int = 10) -> pd.DataFrame:
        q = _norm(query)
        allp = _static_players.get_players()
        exact = [p for p in allp if q in _norm(p["full_name"])]
        if not exact:
            names = {_norm(p["full_name"]): p for p in allp}
            exact = [names[n] for n in difflib.get_close_matches(q, list(names), n=limit, cutoff=0.6)]
        exact.sort(key=lambda p: (not p["is_active"], _norm(p["full_name"]) != q))
        return pd.DataFrame(exact[:limit])

    def player_id(self, player: int | str) -> int:
        if isinstance(player, int) or str(player).isdigit():
            return int(player)
        found = self.find_players(str(player), limit=1)
        if found.empty:
            raise KeyError(f"no player matches {player!r}")
        return int(found.iloc[0]["id"])

    @staticmethod
    def team_id(team: int | str) -> int:
        if isinstance(team, int) or str(team).isdigit():
            return int(team)
        q = _norm(str(team))
        if not q:
            raise KeyError(f"no team matches {team!r}")
        teams = _static_teams.get_teams()
        for t in teams:
            fields = [t["abbreviation"], t["full_name"], t["nickname"], t["city"]]
            if q in (_norm(f) for f in fields):
                return int(t["id"])
        alias_tri = TEAM_NAME_ALIASES.get(_norm_team_key(str(team)))
        if alias_tri:
            for t in teams:
                if t["abbreviation"] == alias_tri:
                    return int(t["id"])
        if len(q) >= 4:
            for t in teams:
                if q in _norm(t["full_name"]):
                    return int(t["id"])
        raise KeyError(f"no team matches {team!r}")

    # -- convenience helpers (all go through .get) ---------------------------
    def player_info(self, player) -> EndpointResult:
        return self.get("commonplayerinfo", player_id=self.player_id(player))

    def player_career(self, player, per_mode: str = "PerGame") -> EndpointResult:
        return self.get("playercareerstats", player_id=self.player_id(player), per_mode36=per_mode)

    def player_game_log(self, player, season: str | None = None, season_type: str = "Regular Season") -> pd.DataFrame:
        return self.get(
            "playergamelog", player_id=self.player_id(player),
            season=season or current_season(), season_type_all_star=season_type,
        ).df()

    def player_awards(self, player) -> pd.DataFrame:
        return self.get("playerawards", player_id=self.player_id(player)).df()

    def shot_chart(self, player, season: str | None = None, season_type: str = "Regular Season", team=0) -> pd.DataFrame:
        return self.get(
            "shotchartdetail", player_id=self.player_id(player), team_id=self.team_id(team),
            season_nullable=season or current_season(), season_type_all_star=season_type,
            context_measure_simple="FGA",
        ).df("Shot_Chart_Detail")

    def team_roster(self, team, season: str | None = None) -> EndpointResult:
        return self.get("commonteamroster", team_id=self.team_id(team), season=season or current_season())

    def team_game_log(self, team, season: str | None = None, season_type: str = "Regular Season") -> pd.DataFrame:
        return self.get(
            "teamgamelog", team_id=self.team_id(team),
            season=season or current_season(), season_type_all_star=season_type,
        ).df()

    def league_player_stats(self, season: str | None = None, per_mode: str = "PerGame",
                            measure_type: str = "Base", season_type: str = "Regular Season", **extra) -> pd.DataFrame:
        return self.get(
            "leaguedashplayerstats", season=season or current_season(), per_mode_detailed=per_mode,
            measure_type_detailed_defense=measure_type, season_type_all_star=season_type, **extra,
        ).df()

    def league_team_stats(self, season: str | None = None, per_mode: str = "PerGame",
                          measure_type: str = "Base", season_type: str = "Regular Season", **extra) -> pd.DataFrame:
        return self.get(
            "leaguedashteamstats", season=season or current_season(), per_mode_detailed=per_mode,
            measure_type_detailed_defense=measure_type, season_type_all_star=season_type, **extra,
        ).df()

    def league_leaders(self, stat: str = "PTS", season: str | None = None, per_mode: str = "PerGame",
                       season_type: str = "Regular Season") -> pd.DataFrame:
        return self.get(
            "leagueleaders", stat_category_abbreviation=stat, season=season or current_season(),
            per_mode48=per_mode, season_type_all_star=season_type,
        ).df()

    def all_player_game_logs(self, season: str | None = None, season_type: str = "Regular Season") -> pd.DataFrame:
        """Every player's every game in ONE request (far cheaper than looping players)."""
        return self.get(
            "playergamelogs", season_nullable=season or current_season(), season_type_nullable=season_type,
        ).df()

    def standings(self, season: str | None = None) -> pd.DataFrame:
        return self.get("leaguestandingsv3", season=season or current_season()).df()

    def schedule(
        self,
        season: str | None = None,
        team: str | int | None = None,
        upcoming_only: bool = False,
        days: int | None = None,
        tz: str = "WAT",
        raw: bool = False,
    ) -> pd.DataFrame:
        """Fetch NBA game schedule with start times converted to WAT (or any timezone).

        Parameters:
            season: NBA season (e.g. '2025/2026', '2026-27'). Defaults to current season.
            team: Optional team filter (e.g. 'Lakers', 'GSW', or integer ID).
            upcoming_only: If True, only returns games that have not yet started.
            days: Limit to games occurring within the next N days.
            tz: Target timezone (default: 'WAT' for West Africa Time / UTC+1).
            raw: If True, returns all 195 raw schedule columns without formatting.
        """
        from .schedule import fetch_schedule

        return fetch_schedule(
            self,
            season=season,
            team=team,
            upcoming_only=upcoming_only,
            days=days,
            tz=tz,
            raw=raw,
        )

    def upcoming_games(
        self,
        days: int = 7,
        team: str | int | None = None,
        tz: str = "WAT",
    ) -> pd.DataFrame:
        """Convenience helper to retrieve upcoming future NBA games in West Africa Time (WAT)."""
        return self.schedule(upcoming_only=True, days=days, team=team, tz=tz)

    def games(self, season: str | None = None, team=None, season_type: str | None = "Regular Season") -> pd.DataFrame:
        """All games (one row per team per game) via LeagueGameFinder."""
        kw = {"season_nullable": season or current_season(), "league_id_nullable": "00"}
        if season_type:
            kw["season_type_nullable"] = season_type
        if team is not None:
            kw["team_id_nullable"] = self.team_id(team)
        return self.get("leaguegamefinder", **kw).df()

    def box_score(self, game_id: str, kind: str = "traditional") -> EndpointResult:
        if kind not in self.BOX_SCORE_KINDS:
            raise ValueError(f"kind must be one of {sorted(self.BOX_SCORE_KINDS)}")
        return self.get(self.BOX_SCORE_KINDS[kind], game_id=game_id)

    def play_by_play(self, game_id: str) -> pd.DataFrame:
        return self.get("playbyplayv3", game_id=game_id).df("PlayByPlay")

    # live (cdn.nba.com) ----------------------------------------------------
    def live_scoreboard(self, tz: str = "WAT") -> pd.DataFrame:
        df = self.get("live.scoreboard").df("games")
        if not df.empty and "gameTimeUTC" in df.columns:
            from .schedule import resolve_timezone
            target_tz, tz_label = resolve_timezone(tz)
            dt_utc = pd.to_datetime(df["gameTimeUTC"], errors="coerce", utc=True)
            dt_local = dt_utc.dt.tz_convert(target_tz)
            col_name = f"time_{tz_label.lower()}"
            df[col_name] = dt_local.dt.strftime(f"%I:%M %p {tz_label}")
        return df

    def live_box_score(self, game_id: str) -> EndpointResult:
        return self.get("live.boxscore", game_id=game_id)

    def live_play_by_play(self, game_id: str) -> pd.DataFrame:
        return self.get("live.playbyplay", game_id=game_id).df("actions")

    def live_odds(self) -> pd.DataFrame:
        return self.get("live.odds").df("odds")

    def football_com_odds(self) -> pd.DataFrame:
        """Fetch live NBA 2-Way Winner (incl. OT), Handicap (incl. OT), and Over/Under (incl. OT) lines from Football.com."""
        url = (
            "https://www.football.com/api/ng/factsCenter/pcUpcomingEvents"
            "?sportId=sr%3Asport%3A2&tournamentId=sr%3Atournament%3A132"
            "&marketId=219,223,225&pageSize=50&pageNum=1"
        )
        res = self.session.fetch(url)
        payload = json.loads(res.text)
        return self._parse_football_com_payload(payload)

    @staticmethod
    def _power_devig(odds_a: float, odds_b: float) -> tuple[float, float]:
        """Compute vig-free implied probabilities via Power Method (p_a^k + p_b^k = 1)."""
        if odds_a <= 1.0 or odds_b <= 1.0:
            return 0.5, 0.5
        if abs(odds_a - odds_b) < 1e-6:
            return 0.5, 0.5
        ra = 1.0 / float(odds_a)
        rb = 1.0 / float(odds_b)
        total = ra + rb
        if abs(total - 1.0) < 1e-9:
            return ra, rb
        lo, hi = 0.5, 5.0
        while (ra ** lo + rb ** lo) < 1.0 and lo > 0.05:
            lo *= 0.5
        while (ra ** hi + rb ** hi) > 1.0 and hi < 50.0:
            hi *= 2.0
        if (ra ** lo + rb ** lo) < 1.0 or (ra ** hi + rb ** hi) > 1.0:
            return ra / total, rb / total
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            if (ra ** mid + rb ** mid) > 1.0:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        pa = ra ** k
        pb = rb ** k
        s = pa + pb
        return pa / s, pb / s

    def _parse_football_com_payload(self, payload: dict[str, Any]) -> pd.DataFrame:
        """Parse Football.com pcUpcomingEvents JSON payload into standardized 2-way, spread, and total rows."""
        tournaments = payload.get("data", {}).get("tournaments", [])

        id_to_tri = {t["id"]: t["abbreviation"] for t in _static_teams.get_teams()}
        rows: list[dict[str, Any]] = []

        for tour in tournaments:
            for ev in tour.get("events", []):
                ev_id = str(ev.get("eventId", ""))
                start_ms = ev.get("estimateStartTime")
                start_utc = pd.to_datetime(start_ms, unit="ms", utc=True) if start_ms else pd.NaT
                h_name = str(ev.get("homeTeamName", "")).strip()
                a_name = str(ev.get("awayTeamName", "")).strip()
                try:
                    h_tid = self.team_id(h_name)
                    a_tid = self.team_id(a_name)
                except Exception as exc:
                    log.warning(
                        "football.com: skipping event %s (%r @ %r): %s",
                        ev_id,
                        a_name,
                        h_name,
                        exc,
                    )
                    continue
                h_tri = id_to_tri.get(h_tid, "")
                a_tri = id_to_tri.get(a_tid, "")

                base_meta = {
                    "event_id": ev_id,
                    "start_time_utc": start_utc,
                    "home_team": h_name,
                    "away_team": a_name,
                    "home_tri": h_tri,
                    "away_tri": a_tri,
                    "home_tid": h_tid,
                    "away_tid": a_tid,
                }
                ev_2way_rows: list[dict[str, Any]] = []
                ev_spread_rows: list[dict[str, Any]] = []
                ev_total_rows: list[dict[str, Any]] = []

                for mkt in ev.get("markets", []):
                    m_id = str(mkt.get("id", ""))
                    outcomes = mkt.get("outcomes", [])
                    if len(outcomes) < 2:
                        continue

                    if m_id == "219":
                        h_out = next((o for o in outcomes if str(o.get("desc", "")).startswith("Home") or str(o.get("id")) == "4"), outcomes[0])
                        a_out = next((o for o in outcomes if str(o.get("desc", "")).startswith("Away") or str(o.get("id")) == "5"), outcomes[1])
                        try:
                            h_odds = float(h_out["odds"])
                            a_odds = float(a_out["odds"])
                        except (KeyError, ValueError, TypeError):
                            continue
                        if h_odds <= 1.0 or a_odds <= 1.0:
                            continue
                        ph_devig, pa_devig = self._power_devig(h_odds, a_odds)
                        ev_2way_rows.append({
                            **base_meta,
                            "market": "2way",
                            "market_desc": "Winner (incl. OT)",
                            "is_main_line": True,
                            "home_spread": 0.0,
                            "away_spread": 0.0,
                            "home_odds": h_odds,
                            "away_odds": a_odds,
                            "home_prob_devig": ph_devig,
                            "away_prob_devig": pa_devig,
                            "open_home_spread": 0.0,
                            "open_away_spread": 0.0,
                            "total_line": 0.0,
                            "over_odds": 0.0,
                            "under_odds": 0.0,
                            "over_prob_devig": 0.0,
                            "under_prob_devig": 0.0,
                            "open_total_line": 0.0,
                            "open_over_odds": 0.0,
                            "open_under_odds": 0.0,
                        })
                    elif m_id == "223":
                        spec = str(mkt.get("specifier", ""))
                        if "hcp=" not in spec:
                            continue
                        try:
                            h_sp = float(spec.split("hcp=")[1].split("&")[0])
                        except ValueError:
                            continue
                        a_sp = -h_sp
                        h_out = next((o for o in outcomes if str(o.get("desc", "")).startswith("Home") or str(o.get("id")) == "1714"), outcomes[0])
                        a_out = next((o for o in outcomes if str(o.get("desc", "")).startswith("Away") or str(o.get("id")) == "1715"), outcomes[1])
                        try:
                            h_odds = float(h_out["odds"])
                            a_odds = float(a_out["odds"])
                        except (KeyError, ValueError, TypeError):
                            continue
                        if h_odds <= 1.0 or a_odds <= 1.0:
                            continue
                        ph_devig, pa_devig = self._power_devig(h_odds, a_odds)
                        ev_spread_rows.append({
                            **base_meta,
                            "market": "spread",
                            "market_desc": f"Handicap (incl. OT) {h_sp:+.1f}",
                            "is_main_line": bool(mkt.get("favourite") == 1),
                            "home_spread": h_sp,
                            "away_spread": a_sp,
                            "home_odds": h_odds,
                            "away_odds": a_odds,
                            "home_prob_devig": ph_devig,
                            "away_prob_devig": pa_devig,
                            "total_line": 0.0,
                            "over_odds": 0.0,
                            "under_odds": 0.0,
                            "over_prob_devig": 0.0,
                            "under_prob_devig": 0.0,
                            "open_total_line": 0.0,
                            "open_over_odds": 0.0,
                            "open_under_odds": 0.0,
                        })
                    elif m_id == "225":
                        spec = str(mkt.get("specifier", ""))
                        if "total=" not in spec:
                            continue
                        try:
                            tot_val = float(spec.split("total=")[1].split("&")[0])
                        except ValueError:
                            continue
                        ov_out = next((o for o in outcomes if str(o.get("desc", "")).startswith("Over") or str(o.get("id")) == "12"), outcomes[0])
                        un_out = next((o for o in outcomes if str(o.get("desc", "")).startswith("Under") or str(o.get("id")) == "13"), outcomes[1])
                        try:
                            over_odds = float(ov_out["odds"])
                            under_odds = float(un_out["odds"])
                        except (KeyError, ValueError, TypeError):
                            continue
                        if over_odds <= 1.0 or under_odds <= 1.0:
                            continue
                        p_over, p_under = self._power_devig(over_odds, under_odds)
                        ev_total_rows.append({
                            **base_meta,
                            "market": "total",
                            "market_desc": f"Over/Under (incl. OT) {tot_val:.1f}",
                            "is_main_line": False,  # Resolved below via closest-to-50/50 odds
                            "home_spread": tot_val,
                            "away_spread": tot_val,
                            "home_odds": over_odds,
                            "away_odds": under_odds,
                            "home_prob_devig": p_over,
                            "away_prob_devig": p_under,
                            "open_home_odds": 0.0,
                            "open_away_odds": 0.0,
                            "open_home_spread": 0.0,
                            "open_away_spread": 0.0,
                            "total_line": tot_val,
                            "over_odds": over_odds,
                            "under_odds": under_odds,
                            "over_prob_devig": p_over,
                            "under_prob_devig": p_under,
                        })

                if ev_2way_rows:
                    tw_row = ev_2way_rows[0]
                    meta_key_2w = f"fc_open_2way:{ev_id}"
                    snap_2w = None
                    try:
                        snap_raw = self.session.cache.meta_get(meta_key_2w) if ev_id else None
                        if snap_raw:
                            snap_2w = json.loads(snap_raw)
                    except Exception:
                        snap_2w = None
                    if not snap_2w:
                        snap_2w = {
                            "open_home_odds": tw_row["home_odds"],
                            "open_away_odds": tw_row["away_odds"],
                        }
                        if ev_id:
                            try:
                                self.session.cache.meta_set(meta_key_2w, json.dumps(snap_2w))
                            except Exception:
                                pass
                    for r2w in ev_2way_rows:
                        r2w["open_home_odds"] = float(snap_2w.get("open_home_odds", tw_row["home_odds"]))
                        r2w["open_away_odds"] = float(snap_2w.get("open_away_odds", tw_row["away_odds"]))
                    rows.extend(ev_2way_rows)

                if ev_spread_rows:
                    if not any(sr["is_main_line"] for sr in ev_spread_rows):
                        main_sp_idx = min(
                            range(len(ev_spread_rows)),
                            key=lambda i: abs(ev_spread_rows[i]["home_odds"] - ev_spread_rows[i]["away_odds"]),
                        )
                        ev_spread_rows[main_sp_idx]["is_main_line"] = True
                    main_sp_row = next(sr for sr in ev_spread_rows if sr["is_main_line"])
                    meta_key_sp = f"fc_open_spread:{ev_id}"
                    snap_sp = None
                    try:
                        snap_raw = self.session.cache.meta_get(meta_key_sp) if ev_id else None
                        if snap_raw:
                            snap_sp = json.loads(snap_raw)
                    except Exception:
                        snap_sp = None
                    if not snap_sp:
                        snap_sp = {
                            "open_home_spread": main_sp_row["home_spread"],
                            "open_away_spread": main_sp_row["away_spread"],
                            "open_home_odds": main_sp_row["home_odds"],
                            "open_away_odds": main_sp_row["away_odds"],
                        }
                        if ev_id:
                            try:
                                self.session.cache.meta_set(meta_key_sp, json.dumps(snap_sp))
                            except Exception:
                                pass
                    for sr in ev_spread_rows:
                        sr["open_home_spread"] = float(snap_sp.get("open_home_spread", main_sp_row["home_spread"]))
                        sr["open_away_spread"] = float(snap_sp.get("open_away_spread", main_sp_row["away_spread"]))
                        sr["open_home_odds"] = float(snap_sp.get("open_home_odds", main_sp_row["home_odds"]))
                        sr["open_away_odds"] = float(snap_sp.get("open_away_odds", main_sp_row["away_odds"]))
                    rows.extend(ev_spread_rows)

                if ev_total_rows:
                    # Football.com marks favourite=1 on the lowest alt line for m_id=225; find true 50/50 main line
                    main_idx = min(
                        range(len(ev_total_rows)),
                        key=lambda i: abs(ev_total_rows[i]["over_odds"] - ev_total_rows[i]["under_odds"]),
                    )
                    ev_total_rows[main_idx]["is_main_line"] = True
                    main_row = ev_total_rows[main_idx]

                    meta_key = f"fc_open_total:{ev_id}"
                    snap = None
                    try:
                        snap_raw = self.session.cache.meta_get(meta_key) if ev_id else None
                        if snap_raw:
                            snap = json.loads(snap_raw)
                    except Exception:
                        snap = None

                    if not snap:
                        snap = {
                            "open_total": main_row["total_line"],
                            "open_over_odds": main_row["over_odds"],
                            "open_under_odds": main_row["under_odds"],
                        }
                        if ev_id:
                            try:
                                self.session.cache.meta_set(meta_key, json.dumps(snap))
                            except Exception:
                                pass

                    for tr in ev_total_rows:
                        tr["open_total_line"] = float(snap.get("open_total", main_row["total_line"]))
                        tr["open_over_odds"] = float(snap.get("open_over_odds", main_row["over_odds"]))
                        tr["open_under_odds"] = float(snap.get("open_under_odds", main_row["under_odds"]))
                    rows.extend(ev_total_rows)

        return pd.DataFrame(rows)

    # pbpstats (possession modeling & lineup stints) -------------------------
    def pbp_game(self, game_id: str, data_provider: str = "live"):
        """Load game into a PBPGame object with reconstructed possessions and stints."""
        from .pbp import load_pbp_game

        cache_dir = self.config.cache_dir / "pbpstats"
        return load_pbp_game(game_id, self.session, cache_dir=cache_dir, data_provider=data_provider)

    def pbp_possessions(self, game_id: str, filter_garbage: bool = False, data_provider: str = "live") -> pd.DataFrame:
        """True possession-level data with start types and transition classification."""
        return self.pbp_game(game_id, data_provider=data_provider).possessions(filter_garbage=filter_garbage)

    def pbp_lineups(self, game_id: str, filter_garbage: bool = False, data_provider: str = "live") -> pd.DataFrame:
        """Aggregated lineup stints with offensive/defensive/net ratings and possessions."""
        return self.pbp_game(game_id, data_provider=data_provider).lineup_stints(filter_garbage=filter_garbage)

    def pbp_shots(self, game_id: str, filter_garbage: bool = False, data_provider: str = "live") -> pd.DataFrame:
        """Detailed shot-level DataFrame with coordinates, distance, and context."""
        return self.pbp_game(game_id, data_provider=data_provider).shots(filter_garbage=filter_garbage)

    def pbp_events(self, game_id: str, filter_garbage: bool = False, data_provider: str = "live") -> pd.DataFrame:
        """Event stream with all 10 players on court on every event."""
        return self.pbp_game(game_id, data_provider=data_provider).events(filter_garbage=filter_garbage)

    # injuries & news feeds --------------------------------------------------
    def injuries(self, team: str | int | None = None) -> pd.DataFrame:
        """Real-time NBA injury report across all 30 teams (or for a specific team)."""
        from .feed import fetch_injuries

        return fetch_injuries(self.session, team=team)

    def news(self, team: str | int | None = None, limit: int = 15) -> pd.DataFrame:
        """Latest NBA news headlines and articles (league-wide or team-specific)."""
        from .feed import fetch_news

        return fetch_news(self.session, team=team, limit=limit)

    # lineups & depth charts -------------------------------------------------
    def depth_chart(self, team: str | int) -> pd.DataFrame:
        """Fetch the full positional depth chart for a team, cross-referenced with live injuries."""
        from .lineups import fetch_depth_chart

        return fetch_depth_chart(self.session, team=team)

    def lineups(
        self,
        team: str | int | None = None,
        game_id: str | None = None,
        include_minutes: bool = True,
    ) -> pd.DataFrame:
        """Intelligently fetch starting lineups:
        1. Returns 'Confirmed' official starters if lineups are posted or game is live/final.
        2. Automatically falls back to 'Projected' starters from team depth charts if official
           lineups are not yet submitted, promoting backups if starters are ruled Out.
        3. Seamlessly calculates and attaches reliable projected minutes for all starters.
        """
        from .lineups import fetch_lineups

        return fetch_lineups(self.session, team=team, game_id=game_id, include_minutes=include_minutes)

    def projected_minutes(self, team: str | int | None = None, game_id: str | None = None) -> pd.DataFrame:
        """Convenience helper to get starting lineups with reliable projected minutes and breakdowns."""
        return self.lineups(team=team, game_id=game_id, include_minutes=True)

    def on_court(self, game_id: str | None = None, team: str | int | None = None) -> pd.DataFrame:
        """Fetch the active 5-man on-court units currently playing on the floor."""
        from .lineups import fetch_on_court

        return fetch_on_court(self.session, game_id=game_id, team=team)

    # optical tracking analytics ---------------------------------------------
    def player_tracking(
        self,
        player: str | int,
        measure: str = "Rebounding",
        season: str | None = None,
        per_mode: str = "PerGame",
        season_type: str = "Regular Season",
    ) -> pd.DataFrame:
        """Fetch modern optical player tracking metrics for a specific player.

        Measures available:
          - 'Rebounding': contested/uncontested rebounds, rebound chances, adjusted chance %, avg distance.
          - 'Passing': passes made/received, potential assists, secondary assists, points created.
          - 'Drives': drives, drive points, drive FG%, passes out of drives, assist %.
          - 'Possessions': touches, time of possession, avg seconds per touch, points per touch.
          - 'Defense': defended shots at rim/perimeter, defensive FG% diff.
          - 'CatchShoot', 'PullUpShot', 'SpeedDistance', 'Efficiency', 'ElbowTouch', 'PaintTouch', 'PostTouch'.
        """
        from .tracking import fetch_player_tracking

        return fetch_player_tracking(
            self,
            player=player,
            measure=measure,
            season=season,
            per_mode=per_mode,
            season_type=season_type,
        )

    def player_rebound_tracking(
        self,
        player: str | int,
        season: str | None = None,
        per_mode: str = "PerGame",
        season_type: str = "Regular Season",
    ) -> pd.DataFrame:
        """Single-player optical rebound tracking (chances, contested %, avg distance)."""
        return self.player_tracking(player, measure="Rebounding", season=season, per_mode=per_mode, season_type=season_type)

    def player_pass_tracking(
        self,
        player: str | int,
        season: str | None = None,
        per_mode: str = "PerGame",
        season_type: str = "Regular Season",
    ) -> pd.DataFrame:
        """Single-player optical passing tracking (potential assists, secondary assists, points created)."""
        return self.player_tracking(player, measure="Passing", season=season, per_mode=per_mode, season_type=season_type)

    # -- diagnostics ---------------------------------------------------------
    def stats(self) -> dict:
        return {
            "transport": self.session.metrics.as_dict(),
            "hosts": self.session.host_status(),
            "cache": self.session.cache.stats() if self.session.cache else None,
        }
